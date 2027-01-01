#include "race.h"
#include <iostream>
void check(bool ok) {if(!ok)throw std::runtime_error("dynamics test failed");}
int main() {
    Env e{{},.04,.04,0};
    State s{{0,0,3},{},{},{},G};
    for(int i=0;i<1000;i++)s=step(s,Cmd{G,{}},e,.005);
    check((s.pos-P{0,0,3}).length()<1e-12 && s.vel.length()<1e-12);
    s.thrust=0;
    for(int i=0;i<200;i++)s=step(s,Cmd{0,{}},e,.005);
    check(std::abs(s.pos.z-3+.5*G)<1e-11 && std::abs(s.vel.z+G)<1e-11);
    State r{{},{},{},{0,0,1},0};
    for(int i=0;i<200;i++)r=step(r,Cmd{0,{0,0,1}},e,.005);
    P axis{1,0,0};
    check((r.att.rot(axis)-P{std::cos(1.),std::sin(1.),0}).length()<2e-6);
    check((r.att.inv(r.att.rot(axis))-axis).length()<1e-12);
    Gate a{{},{1,0,0}},b{{6,1,2},{0,1,0}};
    check(cross({-1,.1,.1},{0,.1,.1},a).inside);
    check(cross({0,.1,.1},{1,.1,.1},a).fraction<0);
    check(!cross({-1,.625,0},{1,.625,0},a).inside);
    check(cross({2,0,0},{-2,0,0},a).fraction<0);
    check(cross({-2,0,0},{2,0,0},a).fraction==.5);
    check(cross({6,0,2},{6,2,2},b).inside);
    for(int i=0;i<6;i++) {
        auto p=plan(a,b,i);
        auto x=p.at(0),y=p.at(p.ticks*DT);
        check((x.p-a.center).length()<1e-10 && (y.p-b.center).length()<1e-10);
        check((x.v-a.normal*3).length()<1e-10 && (y.v-b.normal*3).length()<1e-10);
        check(x.a.length()+y.a.length()<1e-9);
    }
    Outcome z;
    z.decisions=2;
    z.history[0]={0,2};
    z.history[1]={16,4};
    z.cause=1;
    z.end=14;
    Policy pi{-1};
    learn(pi,z);
    check(std::abs(pi.q[0][2]-.324)<1.e-14 && std::abs(pi.q[16][4]-1.8)<1.e-14);
    z.cause=2;
    learn(pi,z);
    check(std::abs(pi.q[16][4]-1.476)<1e-14);
    std::cout<<"Hover, free fall, rotation, aperture edges, six endpoint plans and Q backups passed\n";
}
