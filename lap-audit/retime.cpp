// Same controller, same weights, only the polynomial duration is limited.
#include "race.h"
#include <set>
#include <fstream>
#include <string>
#include <map>
#include <iostream>
using namespace std;
constexpr array<int,3> seeds{251,677,823};
struct Map {Course c; Plans s;};
int key(int seed,int id,int rep) {return 100000*seed+id*10+rep;}
map<int,Map> load(const string& root) {
    ifstream f(root+"/courses.txt");
    string family;
    int id;
    map<int,Map> m;
    while(f>>family>>id) {
        auto& item=m[id];
        for(auto& g:item.c.gate)
            if(!(f>>g.center.x>>g.center.y>>g.center.z>>g.normal.x>>g.normal.y>>g.normal.z))
                throw runtime_error("bad course");
        item.s=prepare(item.c);
    }
    if(m.size()!=85)throw runtime_error("missing course");
    return m;
}
Policy restore(const string& path) {
    ifstream f(path);
    Policy p{};
    f>>p.rule;
    for(auto& scores:p.q)for(auto& x:scores)f>>x;
    if(!f)throw runtime_error("missing weights");
    return p;
}
void print(ostream& f,const Outcome& r,int seed,int id,int env,int arm,int n) {
    f<<seed<<' '<<id<<' '<<env<<' '<<arm<<' '<<n<<' '<<r.cause<<' '<<r.gates<<' '<<r.active
     <<' '<<r.end<<' '<<r.score()<<' '<<r.six;
    for(auto x:r.times)f<<' '<<x;
    for(const auto& t:r.cut)f<<' '<<t.tick<<t.p<<t.v;
    for(int j=0;j<N;j++)f<<' '<<(j<r.decisions?r.history[j].a:-1);
    f<<'\n';
}
static Poly stretch(const Gate& a,const Gate& b,const Poly& base) {
    for(int t=base.ticks;t<=200;t++) {
        P d=b.center-a.center;
        P u=a.normal*(3*t*DT),v=b.normal*(3*t*DT);
        Poly p{a.center,u,d*10-u*6-v*4,d*(-15)+u*8+v*7,d*6-(u+v)*3,t};
        double worst=0;
        for(int j=0;j<=20;j++) {
            P acc=p.at(DT*t*j/20.).a;
            double demand=max({(acc+UP*G).length()/25.,-acc.z/7.,hypot(acc.x,acc.y)/17.});
            worst=max(worst,demand);
        }
        if(worst<=.92 || t==200)return p;
    }
    return base;
}

int main(int argc,char** argv) {
    if(argc<3)return 2;
    string mode=argv[1],root=argv[2];
    auto tracks=load(root);
    set<int> ids;
    if(mode=="dev")ids={0,201};
    else if(mode=="held") {
        for(auto& [id,c]:tracks)if(id>=300)ids.insert(id);
    } else return 3;
    ofstream out(root+"/retime-"+mode+".txt");
    out<<setprecision(17);
    for(int id:ids) {
        auto& m=tracks.at(id);
        Plans limited=m.s;
        int count=0;
        for(int i=0;i<N;i++)for(int j=0;j<6;j++) {
            Poly p=stretch(m.c.gate[i],m.c.gate[(i+1)%N],m.s[i].path[j]);
            if(p.ticks!=m.s[i].path[j].ticks)++count;
            limited[i].path[j]=p;
        }
        if(id==0)cout<<"Vertical knots "<<m.s[3].path[0].ticks<<" -> "
                     <<limited[3].path[0].ticks<<" ticks, altered menus "<<count<<endl;
        for(int seed:seeds)for(int rep=0;rep<3;rep++)for(int arm:{0,1}) {
            if(id==201 && (seed!=251 || rep!=0 || arm!=1))continue;
            auto p=restore(root+"/"+to_string(seed)+"-"+to_string(arm)+".q");
            int env=key(seed,id,rep);
            Random dummy{1};
            for(int n:{4,8})for(bool changed:{false,true}) {
                auto race=fly(m.c,changed?limited:m.s,environment(env),p,dummy,0.,n);
                print(out,race,seed,id,env,arm,n);
            }
        }
    }
    return out.good()?0:4;
}
