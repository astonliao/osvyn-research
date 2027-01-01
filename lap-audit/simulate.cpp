// C++17 simulation runner, separated training and evaluation processes.
#include "race.h"
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <utility>
using namespace std;
static constexpr array<int,3> seeds{251,677,823};
struct Map {Course c; Plans s;};
using Tracks=map<int,Map>;
Tracks load(const string& root) {
    ifstream f(root+"/courses.txt");
    string family;
    int id;
    Tracks m;
    while(f>>family>>id) {
        Course c{};
        for(auto& g:c.gate) {
            if(!(f>>g.center.x>>g.center.y>>g.center.z>>g.normal.x>>g.normal.y>>g.normal.z) ||
               abs(g.normal.length()-1)>1e-10 || g.normal.z!=0)
                throw runtime_error("course directions");
        }
        if(!m.emplace(id,Map{c,prepare(c)}).second)throw runtime_error("duplicate course");
    }
    if(m.size()!=85)throw runtime_error("course count");
    return m;
}
void save(const Policy& p,const string& file) {
    ofstream f(file);
    f<<setprecision(17)<<p.rule<<'\n';
    for(auto& row:p.q) {
        for(double x:row) f<<x<<' ';
        f<<'\n';
    }
    if(!f)throw runtime_error("policy write");
}
Policy restore(const string& file) {
    ifstream f(file);
    Policy p{};
    f>>p.rule;
    for(auto& row:p.q)for(double& x:row)f>>x;
    if(!f || p.rule< -1 || p.rule>=12)throw runtime_error("bad policy");
    return p;
}
void print(ostream& f, const Outcome& result,int seed,int id,int env,int arm,int freq) {
    f<<seed<<' '<<id<<' '<<env<<' '<<arm<<' '<<freq<<' '<<result.cause<<' '<<result.gates
     <<' '<<result.active<<' '<<result.end<<' '<<result.score()<<' '<<result.six;
    for(double t:result.times)f<<' '<<t;
    for(auto t:result.cut)f<<' '<<t.tick<<t.p<<t.v;
    for(int j=0;j<N;j++)f<<' '<<(j<result.decisions?result.history[j].a:-1);
    f<<'\n';
}
int key(int seed,int id,int rep) {return seed*100000+id*10+rep;}
void train(const string& root,const Tracks& m,int seed) {
    string base=root+"/"+to_string(seed);
    Random exploration{uint64_t(seed)};
    ofstream fp(base+".training"),dv(base+".dev");
    fp<<setprecision(17);
    dv<<setprecision(17);
    Policy learner{-1};
    array<array<Policy,12>,2> pool{};
    for(int b=0;b<12;b++) {
        pool[0][b].rule=b;
        for(int j=0;j<120;j++) {
            int k=(j*37+23*b)%120;
            int id=100+k/5, env=key(seed,id,k%5);
            const auto& track=m.at(id);
            double epsilon=.55-.5*b/11.;
            for(int arm=0;arm<2;arm++) {
                auto z=fly(track.c,track.s,environment(env),arm?learner:pool[0][b],exploration,
                           arm?epsilon:0.,4);
                fp<<b<<' '<<arm<<' '<<id<<' '<<env<<' '<<z.cause<<' '<<z.gates
                  <<' '<<z.active<<' '<<z.score()<<' '<<(DT*H-z.score())<<'\n';
                if(arm)learn(learner,z);
            }
        }
        pool[1][b]=learner;
    }
    for(int arm=0;arm<2;arm++) {
        double best=1e10;
        int winner=-1;
        for(int b=0;b<12;b++) {
            double total=0;
            for(int id=200;id<212;id++)for(int rep=0;rep<3;rep++) {
                const auto& track=m.at(id);
                int env=key(seed,id,rep);
                Outcome z=fly(track.c,track.s,environment(env),pool[arm][b],exploration,0.,4);
                dv<<b<<' '<<arm<<' '<<id<<' '<<env<<' '<<z.cause<<' '<<z.gates
                  <<' '<<z.active<<' '<<z.score()<<'\n';
                total+=z.score();
            }
            if(total<best) {winner=b;best=total;}
        }
        const auto& p=pool[arm][winner];
        save(p,base+"-"+to_string(arm)+".q");
        cout<<seed<<" arm "<<arm<<" selected "<<winner<<" mean "<<best/36<<endl;
        for(int rep=0;rep<3;rep++) {
            const auto& track=m.at(0);
            int env=key(seed,0,rep);
            auto z=fly(track.c,track.s,environment(env),p,exploration,0.,4);
            dv<<-1<<' '<<arm<<' '<<0<<' '<<env<<' '<<z.cause<<' '<<z.gates
              <<' '<<z.active<<' '<<z.score()<<'\n';
        }
    }
    if(!fp || !dv)throw runtime_error("training output");
}
void evaluate(const string& root,const Tracks& tracks) {
    ofstream out(root+"/held.txt");
    out<<setprecision(17);
    for(int seed:seeds)for(int arm=0;arm<2;arm++) {
        auto p=restore(root+"/"+to_string(seed)+"-"+to_string(arm)+".q");
        Random rng{1};
        for(auto& [id,m]:tracks)if(id>=300)for(int rep=0;rep<3;rep++) {
            int k=key(seed,id,rep);
            for(int sub:{4,8}) {
                auto r=fly(m.c,m.s,environment(k),p,rng,0.,sub);
                print(out,r,seed,id,k,arm,sub);
            }
        }
        cout<<"Scored seed "<<seed<<" arm "<<arm<<endl;
    }
    if(!out)throw runtime_error("results write");
}
void replay(const string& root,const Tracks& tracks,int seed,int arm,int id,int rep,int sub) {
    if(arm<0 || arm>1 || rep<0 || rep>=3 || (sub!=4 && sub!=8))throw runtime_error("bad arguments");
    auto p=restore(root+"/"+to_string(seed)+"-"+to_string(arm)+".q");
    const auto& m=tracks.at(id);
    Random rng{1};
    auto e=environment(key(seed,id,rep));
    cout<<setprecision(17)<<e.wind<<' '<<e.kt<<' '<<e.kw<<' '<<e.drag<<'\n';
    auto z=fly(m.c,m.s,e,p,rng,0.,sub,&cout);
    cout<<"end ";
    print(cout,z,seed,id,key(seed,id,rep),arm,sub);
}
int main(int argc,char** argv) {
    try {
        if(argc<3)throw runtime_error("expected mode and working directory");
        string mode=argv[1],root=argv[2];
        auto tracks=load(root);
        if(mode=="fit" && argc==3)for(int seed:seeds)train(root,tracks,seed);
        else if(mode=="test" && argc==3)evaluate(root,tracks);
        else if(mode=="trace" && argc==8)replay(root,tracks,stoi(argv[3]),stoi(argv[4]),stoi(argv[5]),
                                                stoi(argv[6]),stoi(argv[7]));
        else throw runtime_error("unsupported command");
    } catch(const exception& e) {
        cerr<<e.what()<<'\n';
        return 1;
    }
}
