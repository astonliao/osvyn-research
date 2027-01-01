#include "search.hpp"
#include <map>
using namespace audit;
using Plan=std::map<std::string,std::string>;

void recover(const Tree& t,int index,int h,const std::string& path,Plan& out) {
    require(index>=0);
    const auto& n=t.nodes.at(index);
    require(n.win==1);
    if(h%2) {
        int j=n.mate<0?t.pick(n,true,true):n.mate;
        auto& edge=n.edges.at(j);
        auto move=uci::moveToUci(edge.move);
        require(out.emplace(path,move).second);
        if(n.mate<0)recover(t,edge.child,h-1,path+move,out);
    } else {
        require(!n.edges.empty());
        for(auto& e:n.edges)recover(t,e.child,h-1,path+uci::moveToUci(e.move),out);
    }
}

struct Dfs {
    Tree tree;
    int visited=0;
    explicit Dfs(const Net& net,Mode mode,int budget):tree(net,mode,budget){}
    int solve(Board& b,int h,const std::string& path,Plan& solution) {
        if(visited==tree.limit)return 0;
        ++visited;
        Node n;
        tree.expand(n,b,h);
        if(n.win!=0){
            if(n.win==1&&n.mate>=0) {
                require(h%2);
                solution[path]=uci::moveToUci(n.edges[n.mate].move);
            }
            return n.win;
        }
        std::stable_sort(n.edges.begin(),n.edges.end(),
            [](const Edge& a,const Edge& z){return a.prior>z.prior;});
        for(auto& edge:n.edges){
            std::string u=uci::moveToUci(edge.move);
            Plan answer;
            b.makeMove(edge.move);
            int ok=solve(b,h-1,path+u,answer);
            b.unmakeMove(edge.move);
            if(!ok)return 0;
            if(h%2){
                if(ok>0){
                    solution[path]=u;
                    solution.insert(answer.begin(),answer.end());
                    return 1;
                }
            } else {
                if(ok<0)return -1;
                solution.insert(answer.begin(),answer.end());
            }
        }
        return h%2?-1:1;
    }
};

int main(int argc,char** argv){
    try {
        require(argc==3&&std::string(argv[1])=="serve");
        Net net;
        if(std::string(argv[2])!="-") {
            std::ifstream from(argv[2]);
            for(auto v:{&net.policy,&net.value})
                for(double& x:*v)require(bool(from>>x)&&std::isfinite(x));
            std::string rest;
            require(!(from>>rest));
        }
        int mode,budget;
        while(std::cin>>mode>>budget) {
            std::string fen;
            std::getline(std::cin>>std::ws,fen);
            Board b(fen);
            Plan plan;
            require(mode>=0&&mode<=4);
            int code=0;
            if(mode<3) {
                const Mode method[]={PROTECTED,CONTROL,PROOF};
                Tree t(net,method[mode],budget);
                int chosen=t.play(b,5);
                const Node& n=t.nodes[0];
                code=n.win;
                require(n.visits==int(t.nodes.size()));
                if(code==1)recover(t,0,5,"",plan);
                std::cout<<code<<" "<<n.visits<<" "<<t.actions<<" "<<t.checked<<" "
                         <<(chosen<0?"-":uci::moveToUci(n.edges[chosen].move));
            } else {
                Dfs d(net,mode==3?CONTROL:PROTECTED,budget);
                code=d.solve(b,5,"",plan);
                std::cout<<code<<" "<<d.visited<<" "<<d.tree.actions<<" "<<d.tree.checked<<" -";
            }
            if(code==1)for(const auto& [path,move]:plan)std::cout<<" "<<path<<":"<<move;
            std::cout<<std::endl;
        }
        return 0;
    } catch(...) {
        std::cerr<<"Invalid input or plan extraction error\n";
        return 1;
    }
}
