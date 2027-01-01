// Identical fixed clocks for all policies. One decision per polynomial segment.
#pragma once
#include "model.h"
#include <ostream>
#include <iomanip>

struct Random {
    uint64_t state;
    double u() {
        state=state*6364136223846793005ULL+1442695040888963407ULL;
        return double(state>>11)*0x1.0p-53;
    }
    double between(double a,double b) {return a+(b-a)*u();}
};
inline Env environment(uint64_t key) {
    Random r{key};
    r.u();
    return {{r.between(-2,2),r.between(-2,2),r.between(-.5,.5)},
            r.between(.027,.065),r.between(.025,.055),r.between(.06,.20)};
}

using Scores = array<double,6>;
using Table = array<Scores,7*8*2>;
struct Policy {
    int rule;
    Table q{};
    int act(int state,const Stage& s,double eps,Random& rng) const {
        if(rule>=0 && rule<6)return rule;
        if(rule>=6) {
            constexpr array<double,6> bound{.68,.80,.92,1.04,1.16,1.32};
            for(int k=5;k>0;k--)if(s.load[k]<=bound.at(rule-6))return k;
            return 0;
        }
        if(eps>0 && rng.u()<eps)return int(6*rng.u());
        const auto& values=q.at(state);
        return int(std::max_element(values.begin(),values.end())-values.begin());
    }
};
struct Action {int s,a;};
struct Tail {int tick=-1; P p,v;};
struct Outcome {
    int gates=0;
    int cause=0; // 1 finish, 2 outside aperture, 3 altitude, 4 late, 5 timeout
    int active=0,decisions=0;
    double end=H*DT,six=-1;
    array<Tail,5> cut{};
    array<Action,N> history{};
    array<double,N> times{};
    double score() const {return cause==1?end:H*DT;}
};

inline std::ostream& operator<<(std::ostream& f,P v) {
    return f<<' '<<v.x<<' '<<v.y<<' '<<v.z;
}
inline void snapshot(std::ostream& f,const State& x) {
    f<<x.pos<<x.vel<<' '<<x.att.w<<x.att.v<<x.omega<<' '<<x.thrust;
}
inline Outcome fly(const Course& c,const Plans& stages,const Env& env,const Policy& pilot,
                   Random& rng,double eps,int substeps,std::ostream* log=nullptr) {
    Outcome out;
    const double h=DT/substeps;
    State x{c.gate[0].center,c.gate[0].normal*3,{}, {},G};
    int stage=-1,until=0,begin=0;
    const Poly* path=nullptr;
    double due=0;
    for(int i=0;i<H;i++) {
        const bool live=!out.cause;
        if(live && i==until && stage+1<N) {
            ++stage;
            const auto& s=stages[stage];
            bool off=(x.pos-c.gate[stage].center).length()>.18 ||
                     (x.vel-c.gate[stage].normal*3).length()>1.2;
            int state=16*stage+2*s.bin+off;
            int a=pilot.act(state,s,eps,rng);
            out.history[out.decisions++]={state,a};
            path=&s.path[a];
            begin=i;
            until=i+path->ticks;
            if(out.gates==stage)due=DT*until+.40;
        }
        // Compute all controls at all ticks. Discard dynamics after entering the absorbing state.
        Cmd cmd=command(x,*path,(i-begin)*DT);
        if(live)++out.active;
        for(int j=0;j<substeps;j++) {
            double time=(i*substeps+j)*h;
            State y=step(x,cmd,env,h);
            if(!std::isfinite(y.pos.z) || y.vel.length()>50 || y.thrust>25.000001 || y.thrust<.999999)
                throw std::runtime_error("outside simulation envelope");
            if(out.cause) {
                // Consume equal dynamics work. Do not leak absorbing steps into scores.
                volatile double discarded=y.pos.z+y.vel.y+y.att.w+y.omega.x+y.thrust;
                (void)discarded;
                continue;
            }
            if(log) {
                *log<<time<<' '<<h;
                snapshot(*log,x);
                *log<<' '<<cmd.thrust<<cmd.omega;
                snapshot(*log,y);
                *log<<'\n';
            }
            auto event=cross(x.pos,y.pos,c.gate[(out.gates+1)%N]);
            if(y.pos.z<=0) {
                out.cause=3;
            } else if(event.fraction>=0) {
                if(!event.inside)out.cause=2;
                else {
                    out.times[out.gates++]=time+event.fraction*h;
                    if(out.gates==6)out.six=out.times[5];
                    if(out.gates==N) {
                        out.cause=1;
                        out.end=out.times[6];
                    } else if(out.gates==stage)due=DT*until+.40;
                }
            }
            if(!out.cause && out.gates<=stage && time+h>due+1.e-10)out.cause=4;
            if(out.cause>1)out.end=time+h;
            x=y;
        }
        if(!out.cause && out.gates==6 && i+1<H) {
            for(int k=0;k<5;k++)
                if(out.cut[k].tick<0 && (i+1)*DT+1e-10>=out.six+.50*k)
                    out.cut[k]={i+1,x.pos,x.vel};
        }
    }
    if(!out.cause)out.cause=5;
    return out;
}

inline void learn(Policy& pi,const Outcome& tr) {
    // One reverse-order Q-learning sweep. Undiscounted terminal benefit saves time off the cap.
    double target=H*DT-tr.score();
    for(int i=tr.decisions-1;i>=0;--i) {
        Action a=tr.history.at(i);
        auto& row=pi.q.at(a.s);
        row.at(a.a)+=.18*(target-row.at(a.a));
        target=*std::max_element(row.begin(),row.end());
    }
}
