// Single-threaded binary gradient boosting on bounded integer features.
// Input tables contain exactly one label-byte and 37 feature-bytes per row.
// Scoring requires no labels. Development and evaluation are never opened in fit mode.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int columns = 37;
constexpr double shrinkage = .10, penalty = 4.;
using Row = std::array<unsigned char,columns>;
using Matrix = std::vector<Row>;
using Indices = std::vector<int>;

void require(bool x) {
    if (!x) throw std::runtime_error("invalid model or table");
}

struct Bin {
    double g=0., h=0.;
    int n=0;
    Bin& operator+=(const Bin& other) {
        g+=other.g; h+=other.h; n+=other.n;
        return *this;
    }
    Bin minus(const Bin& other) const {return {g-other.g,h-other.h,n-other.n};}
    double quality() const {return g*g/(h+penalty);}
};

struct Node {
    int feature=-1, split=0;
    double amount=0;
};

struct Tree {
    std::array<Node,31> nodes{};
    double predict(const Row& row) const {
        int j=0;
        while (nodes.at(j).feature!=-1) {
            const auto& node=nodes.at(j);
            j=2*j+1+(row.at(node.feature)>node.split);
        }
        return nodes.at(j).amount;
    }
    void build(int j,const Matrix& x,const Indices& subset,const std::vector<Bin>& deriv,const Indices& order) {
        Bin all;
        for (int i:subset)all+=deriv[i];
        Node& node=nodes.at(j);
        node.amount=std::clamp(-all.g/(penalty+all.h),-3.,3.);
        if (j>=15 || all.n<32) return;
        double best=1.e-10;
        for (int feature:order) {
            std::array<Bin,256> bins{};
            for (int i:subset)bins[x[i][feature]]+=deriv[i];
            Bin left;
            for (int k=0;k<255;k++) {
                if (bins[k].n==0)continue;
                left+=bins[k];
                auto right=all.minus(left);
                if (left.n<16 || right.n<16)continue;
                double gain=left.quality()+right.quality()-all.quality();
                if (gain>best) {
                    best=gain;
                    node.feature=feature;
                    node.split=k;
                }
            }
        }
        if (node.feature==-1)return;
        Indices a,b;
        for (int i:subset) (x[i][node.feature]<=node.split?a:b).push_back(i);
        require(a.size()>=16 && b.size()>=16);
        build(j*2+1,x,a,deriv,order);
        build(j*2+2,x,b,deriv,order);
    }
};

double prob(double score) {return 1./(1.+std::exp(-score));}

void fit(const std::string& path,const std::string& model,int seed) {
    std::ifstream src(path,std::ios::binary);
    require(src.good());
    Matrix data;
    Indices y;
    while (src.peek()!=EOF) {
        int v=src.get();
        require(v==0 || v==1);
        Row x;
        src.read(reinterpret_cast<char*>(x.data()),columns);
        require(src.good());
        y.push_back(v);
        data.push_back(x);
    }
    const size_t n=data.size();
    int pos=std::accumulate(y.begin(),y.end(),0);
    require(n<1000000 && pos>0 && pos<int(n));
    std::ofstream out(model);
    out<<std::setprecision(17);
    double initial=std::log(32.*pos/(n-pos));
    out<<initial<<'\n';
    std::vector<double> score(n,initial);
    std::vector<Bin> grad(n);
    Indices ids(n);
    std::iota(ids.begin(),ids.end(),0);
    std::mt19937 random(seed);
    for (int t=0;t<96;t++) {
        Indices order(columns);
        std::iota(order.begin(),order.end(),0);
        for (int j=0;j<24;j++) {
            // Rejection sampling, reproducible across standard-library implementations.
            uint64_t width=columns-j;
            uint64_t cutoff=(uint64_t(1)<<32)/width*width;
            uint64_t u;
            do {u=random();} while (u>=cutoff);
            std::swap(order[j],order[j+u%width]);
        }
        order.resize(24);
        for (size_t i=0;i<n;i++) {
            double p=prob(score[i]),w=y[i]?32.:1.;
            grad[i]={w*(p-y[i]),w*p*(1-p),1};
        }
        Tree m;
        m.build(0,data,ids,grad,order);
        for (auto node:m.nodes)out<<node.feature<<' '<<node.split<<' '<<node.amount<<'\n';
        double loss=0.;
        for (size_t i=0;i<n;i++) {
            score[i]+=shrinkage*m.predict(data[i]);
            loss+=(y[i]?32.:1.)*std::log1p(std::exp(y[i]?-score[i]:score[i]));
        }
        require(std::isfinite(loss));
        std::cout<<std::setprecision(17)<<loss/n<<'\n';
    }
    require(out.good());
}

void apply(const std::string& file,const std::string& model,const std::string& target) {
    std::ifstream src(file,std::ios::binary),reader(model);
    std::ofstream out(target,std::ios::binary);
    require(src.good() && reader.good() && out.good());
    double initial;
    reader>>initial;
    std::array<Tree,96> trees;
    for (auto& m:trees)for (auto& node:m.nodes) {
        reader>>node.feature>>node.split>>node.amount;
        require(reader.good() && node.feature>=-1 && node.feature<columns && node.split>=0 &&
                node.split<255 && std::isfinite(node.amount) && std::abs(node.amount)<=3.);
    }
    require(std::isfinite(initial));
    reader>>std::ws;
    require(reader.eof());
    while (src.peek()!=EOF) {
        Row x;
        src.read(reinterpret_cast<char*>(x.data()),columns);
        require(src.good());
        double score=initial;
        for (int k=0;k<96;k++) {
            score+=shrinkage*trees[k].predict(x);
            if (k%32==31) {
                double p=prob(score);
                out.write(reinterpret_cast<const char*>(&p),sizeof(p));
            }
        }
    }
    require(out.good());
}
}

int main(int argc,char** argv) {
    try {
        require(argc==5);
        std::string mode=argv[1];
        if (mode=="fit")fit(argv[2],argv[3],std::stoi(argv[4]));
        else if (mode=="apply")apply(argv[2],argv[3],argv[4]);
        else return 2;
    } catch (const std::exception&) {
        std::cerr<<"Invalid training input or decision forest\n";
        return 3;
    }
}
