// Additional proof-number controls and a diagnostic with a supplied first action.
#define main frozen_driver
#include "plan.cpp"
#undef main

void improve(Tree& t,Board& b,int idx,int h){
    Node& n=t.nodes.at(idx);
    const bool attack=h%2;
    require(n.win==0);
    if(!n.visits) {
        t.expand(n,b,h);
    } else {
        auto& e=n.edges[t.pick(n,attack,false)];
        if(e.child<0) {
            require(t.nodes.size()<t.nodes.capacity());
            e.child=int(t.nodes.size());
            t.nodes.emplace_back();
        }
        b.makeMove(e.move);
        improve(t,b,e.child,h-1);
        b.unmakeMove(e.move);
    }
    ++n.visits;
    if(!n.win)t.propagate(n,attack);
}

int main(int argc,char** argv){
    try {
        require(argc==3&&std::string(argv[1])=="serve");
        std::ifstream stream(argv[2]);
        Net net;
        for(auto v:{&net.policy,&net.value})
            for(double& x:*v)require(bool(stream>>x)&&std::isfinite(x));
        int mode,cap;
        std::string supplied,fen;
        while(std::cin>>mode>>cap>>supplied) {
            require(mode>=0&&mode<=3);
            std::getline(std::cin>>std::ws,fen);
            Board b(fen);
            Tree t(net,mode<2?PROOF:PROTECTED,cap);
            Node& n=t.nodes[0];
            if(mode<2){
                t.learned=mode==1;
                while(n.visits<cap&&!n.win)improve(t,b,0,5);
            } else if(mode==2) {
                t.visit(0,b,5);
                require(!n.win);
                auto& a=n.edges;
                a.erase(std::remove_if(a.begin(),a.end(),[&](const Edge& e){
                    return uci::moveToUci(e.move)!=supplied;
                }),a.end());
                require(a.size()==1);
                while(n.visits<cap&&!n.win)t.visit(0,b,5);
            } else t.play(b,5);
            require(n.visits==int(t.nodes.size()));
            std::cout<<n.win<<" "<<n.visits<<" "<<t.actions<<" "<<t.checked;
            if(n.win==1) {
                Plan plan;
                recover(t,0,5,"",plan);
                for(const auto& [path,move]:plan)std::cout<<" "<<path<<":"<<move;
            }
            std::cout<<std::endl;
        }
        return 0;
    }catch(...){
        std::cerr<<"Invalid comparison state\n";
        return 1;
    }
}
