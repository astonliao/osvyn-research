#include "search.hpp"
using namespace audit;

struct Example {
    std::vector<Edge> actions;
    Vec state;
    std::vector<double> targets;
    double reward=0;
    explicit Example(const Tree& tree) {
        const auto& n=tree.nodes.front();
        actions=n.edges;
        state=n.x;
        double total=0;
        for(auto e:n.edges) {
            double mass=e.child<0?0.:double(tree.nodes[e.child].visits)/(n.visits-1);
            targets.push_back(mass);
            total+=mass;
        }
        require(std::abs(total-1.)<1e-10);
    }
    void train(Net& model,double step) {
        prior(actions,model.policy);
        double value=std::tanh(dot(model.value,state));
        for(size_t i=0;i<state.size();++i)
            model.value[i]+=step*(reward-value)*(1.-value*value)*state[i];
        for(size_t j=0;j<actions.size();++j) {
            double err=targets[j]-actions[j].prior;
            for(size_t i=0;i<state.size();++i)
                model.policy[i]+=step*err*actions[j].x[i];
        }
    }
};
void fit(int seed,const std::string& file) {
    std::mt19937 rng(seed);
    int n;
    std::cin>>n;
    require(n>0&&n<10000);
    std::vector<std::pair<int,std::string>> starts;
    for(int i=0;i<n;++i) {
        int h;
        std::string fen;
        std::cin>>h;
        require(h==3||h==5);
        std::getline(std::cin>>std::ws,fen);
        starts.emplace_back(h,fen);
    }
    Net net;
    std::uniform_int_distribution<int> init(0,n-1);
    for(int round=1;round<=4;++round) {
        std::vector<Example> batch;
        for(int j=0;j<512;++j) {
            int id=init(rng);
            const auto& [length,start]=starts[id];
            Board b(start);
            int outcome=-1,used=0;
            std::vector<Example> seq;
            std::cout<<"episode "<<id;
            for(int h=length;h>=1;--h) {
                Tree t(net,PUCT,32);
                int chosen=t.play(b,h,&rng);
                auto& root=t.nodes.front();
                used+=root.visits;
                if(chosen<0) {
                    require(root.win!=0);
                    outcome=root.win;
                    break;
                }
                if(!root.win)seq.emplace_back(t);
                Move m=root.edges[chosen].move;
                std::cout<<" "<<uci::moveToUci(m);
                b.makeMove(m);
                if(root.win){outcome=root.win;break;}
            }
            std::cout<<" | "<<outcome<<" "<<seq.size()<<" "<<used<<std::endl;
            int keep=-1;
            std::cin>>keep;
            require(keep==0||keep==1);
            if(keep)for(auto& record:seq){record.reward=outcome;batch.push_back(std::move(record));}
        }
        require(!batch.empty());
        for(int epoch=0;epoch<3;++epoch) {
            std::shuffle(batch.begin(),batch.end(),rng);
            for(auto& record:batch)record.train(net,.012/std::sqrt(round));
        }
        std::cout<<"batch "<<batch.size()<<std::endl;
    }
    std::ofstream dest(file);
    dest<<std::setprecision(17);
    for(auto matrix:{net.policy,net.value})for(double x:matrix){require(std::isfinite(x));dest<<x<<"\n";}
    require(dest.good());
}

void serve(const std::string& file) {
    Net net;
    if(file!="-") {
        std::ifstream from(file);
        for(auto v:{&net.policy,&net.value})
            for(double& x:*v)require(bool(from>>x)&&std::isfinite(x));
        std::string rest;
        require(!(from>>rest));
    }
    int mode,h,budget;
    while(std::cin>>mode>>h>>budget) {
        std::string fen;
        std::getline(std::cin>>std::ws,fen);
        Board b(fen);
        Movelist moves;
        movegen::legalmoves(moves,b);
        if(mode==5) {
            std::cout<<(b.inCheck()?"check":"clear");
            for(Move move:moves)std::cout<<" "<<uci::moveToUci(move);
            std::cout<<std::endl;
            continue;
        }
        require(mode>=0&&mode<=4);
        Tree t(net,Mode(mode),budget);
        int z=t.play(b,h);
        const Node& root=t.nodes.front();
        std::string action=z<0?"-":uci::moveToUci(root.edges[z].move);
        std::cout<<action<<" "<<root.visits<<" "<<t.nodes.size()<<" "<<root.win
                 <<" "<<t.actions<<" "<<t.checked;
        for(const auto& e:root.edges)std::cout<<" "<<uci::moveToUci(e.move);
        std::cout<<std::endl;
    }
}
int main(int argc,char** argv) {
    try {
        if(argc==4&&std::string(argv[1])=="fit")fit(std::stoi(argv[2]),argv[3]);
        else if(argc==3&&std::string(argv[1])=="serve")serve(argv[2]);
        else return 2;
    } catch(...) {
        std::cerr<<"Invalid input or failed search invariant\n";
        return 1;
    }
    return 0;
}
