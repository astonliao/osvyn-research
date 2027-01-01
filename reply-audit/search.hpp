// Osvyn Research. Five-ply adversarial tactics with a shared legal move generator.
#pragma once
#include "chess.hpp"
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <random>
#include <stdexcept>
#include <vector>
#include <algorithm>
#include <string>
#include <sstream>

namespace audit {
using namespace chess;
using Vec=std::array<double,22>;
constexpr int INF=100000000;
enum Mode { PUCT, PROTECTED, PROOF, FIXED, CONTROL };

inline void require(bool ok) { if(!ok) throw std::runtime_error("invalid search state"); }
inline double dot(const Vec& a,const Vec& b) {
    double v=0;
    for(size_t j=0;j<a.size();++j) v+=a[j]*b[j];
    return v;
}
struct Net { Vec policy{}, value{}; };
struct Edge {
    Move move;
    int child=-1;
    double bias=0,prior=0;
    Vec x{};
    explicit Edge(Move m):move(m){}
};
struct Node {
    std::vector<Edge> edges;
    Vec x{};
    int visits=0,win=0,pn=1,dn=1,mate=-1;
    double total=0;
    void exact(int result) {
        require(result==1||result==-1);
        win=result;
        pn=result==1?0:INF;
        dn=result==1?INF:0;
    }
};
inline int distance(Square a,Square b) {
    return std::max(std::abs(int(a.file())-int(b.file())),std::abs(int(a.rank())-int(b.rank())));
}
inline double prior(std::vector<Edge>& edges,const Vec& w) {
    double top=-1e100,sum=0;
    for(auto& e:edges) {
        e.prior=e.bias+dot(e.x,w);
        top=std::max(top,e.prior);
    }
    for(auto& e:edges) sum+=e.prior=std::exp(e.prior-top);
    require(std::isfinite(sum)&&sum>0);
    for(auto& e:edges) e.prior/=sum;
    return sum;
}
struct Tree {
    std::vector<Node> nodes;
    const Net& weights;
    const Mode mode;
    int limit,actions=0,checked=0;
    bool aware,learned;

    Tree(const Net& net,Mode m,int budget):weights(net),mode(m),limit(budget),
        aware(m==PROTECTED||m==CONTROL||m==PROOF),learned(m==PUCT||m==PROTECTED) {
        require(budget>1&&budget<=4096);
        nodes.reserve(budget+1);
        nodes.emplace_back();
    }

    double expand(Node& n,Board& b,int h) {
        const bool attack=h%2;
        Movelist moves;
        movegen::legalmoves(moves,b);
        actions+=moves.size();
        if(moves.empty()) {
            n.exact(!attack&&b.inCheck()?1:-1);
            return n.win;
        }
        const auto side=b.sideToMove();
        const Square opp=b.kingSq(~side),own=b.kingSq(side);
        int checks=0,captures=0,minimum=64;
        for(Move m:moves) {
            Edge e(m);
            int piece=b.at<PieceType>(m.from());
            bool capture=b.isCapture(m),promote=m.typeOf()==Move::PROMOTION;
            bool check=b.givesCheck(m)!=CheckType::NO_CHECK;
            int replies=64;
            if(check) {
                ++checked;
                b.makeMove(m);
                require(b.inCheck());
                Movelist responses;
                movegen::legalmoves(responses,b);
                replies=responses.size();
                b.unmakeMove(m);
                if(!replies && n.mate<0) n.mate=int(n.edges.size());
                ++checks;
                minimum=std::min(minimum,replies);
            }
            captures+=capture;
            double force=check?1./(1+replies):0.;
            e.bias=(attack?2.8:1.)*check+.55*capture+promote+(attack?3.:1.)*force;
            e.x[0]=check; e.x[1]=capture; e.x[2]=promote;
            e.x[3]=force; e.x[4]=check&&capture; e.x[5]=distance(m.to(),opp)/7.;
            e.x[6]=distance(m.to(),own)/7.; e.x[7]=distance(m.to(),m.from())/7.;
            e.x[8+piece]=1;
            e.x[14]=attack&&check; e.x[15]=attack&&capture;
            e.x[16]=attack?force:0.; e.x[17]=attack?e.x[5]:0.;
            e.x[18]=h/5.*check; e.x[19]=h/5.*capture;
            e.x[20]=check&&replies==1; e.x[21]=attack&&check&&replies==1;
            n.edges.push_back(e);
        }
        if(n.mate>=0||h==1) {
            n.exact(n.mate>=0?(attack?1:-1):-1);
            return n.win;
        }
        n.x[0]=1.; n.x[h]=1.; n.x[6]=attack;
        n.x[7]=b.inCheck(); n.x[8]=moves.size()/50.; n.x[9]=checks/8.;
        n.x[10]=captures/8.; n.x[11]=1./(1+minimum);
        n.x[12]=checks>0; n.x[13]=distance(own,opp)/7.;
        for(int j=0;j<8;++j)n.x[14+j]=attack?n.x[6+j]:0.;
        prior(n.edges,learned?weights.policy:Vec{});
        return learned?std::tanh(dot(n.x,weights.value)):0.;
    }

    void propagate(Node& n,bool attack) {
        int p=attack?INF:0,d=attack?0:INF;
        for(const auto& edge:n.edges) {
            int a=edge.child<0?1:nodes[edge.child].pn;
            int b=edge.child<0?1:nodes[edge.child].dn;
            p=attack?std::min(p,a):std::min(INF,p+a);
            d=attack?std::min(INF,d+b):std::min(d,b);
        }
        if(!p||!d)n.exact(p==0?1:-1);
        else {n.pn=p;n.dn=d;}
    }

    int pick(const Node& n,bool attack,bool finalMove) const {
        int best=-1;
        std::array<double,3> score{};
        for(int j=0;j<int(n.edges.size());++j) {
            const auto& e=n.edges[j];
            const Node* c=e.child<0?nullptr:&nodes[e.child];
            int visits=c?c->visits:0;
            int solved=(c&&aware)?(attack?c->win:-c->win):0;
            if(!finalMove&&solved) continue;
            double rank=visits;
            if(mode==PROOF)rank=-(c?(attack?c->pn:c->dn):1);
            else if(!finalMove) {
                double q=visits?(attack?c->total:-c->total)/visits:0.;
                rank=q+1.5*e.prior*std::sqrt(n.visits)/(1+visits);
            }
            std::array<double,3> value={double(solved),rank,e.prior};
            if(best<0||value>score){score=value;best=j;}
        }
        require(best>=0);
        return best;
    }

    double visit(int index,Board& b,int h) {
        Node& n=nodes[index];
        const bool attack=h%2;
        double v;
        if(!n.visits) v=expand(n,b,h);
        else if(n.win) v=n.win;
        else {
            Edge& e=n.edges[pick(n,attack,false)];
            if(e.child<0) {
                require(nodes.size()<nodes.capacity());
                e.child=int(nodes.size());
                nodes.emplace_back();
            }
            b.makeMove(e.move);
            v=visit(e.child,b,h-1);
            b.unmakeMove(e.move);
            if(aware) {
                propagate(n,attack);
                if(n.win)v=n.win;
            }
        }
        n.total+=v;
        ++n.visits;
        return v;
    }

    int play(Board& b,int h,std::mt19937* rng=nullptr) {
        require(h>=1&&h<=5);
        visit(0,b,h);
        Node& root=nodes.front();
        if(root.win)return root.mate;
        if(rng) {
            std::gamma_distribution<double> dirichlet(.3,1.);
            std::vector<double> noise;
            double sum=0;
            for(size_t i=0;i<root.edges.size();++i)sum+=noise.emplace_back(dirichlet(*rng));
            require(sum>0.);
            for(size_t i=0;i<noise.size();++i)
                root.edges[i].prior=.75*root.edges[i].prior+.25*noise[i]/sum;
        }
        while(root.visits<limit&&!root.win)visit(0,b,h);
        require(int(nodes.size())<=limit);
        if(rng) {
            std::uniform_int_distribution<int> uniform(0,root.visits-2);
            int sample=uniform(*rng);
            for(int i=0;i<int(root.edges.size());++i){
                int child=root.edges[i].child;
                if(child>=0&&(sample-=nodes[child].visits)<0)return i;
            }
            require(false);
        }
        return pick(root,h%2,true);
    }
};
}  // namespace audit
