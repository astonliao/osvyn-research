// Osvyn Research. Reduced free-flight model for offline benchmark traces.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

using std::array;
constexpr int N = 7, H = 1200;
constexpr double G = 9.81, PI = 3.14159265358979323846, DT = .020;
struct Vec {
    double x=0,y=0,z=0;
    Vec operator+(Vec b) const {return {x+b.x,y+b.y,z+b.z};}
    Vec operator-(Vec b) const {return {x-b.x,y-b.y,z-b.z};}
    Vec operator*(double k) const {return {x*k,y*k,z*k};}
    double dot(Vec b) const {return x*b.x+y*b.y+z*b.z;}
    Vec cross(Vec b) const {return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    double length() const {return std::sqrt(dot(*this));}
    Vec unit() const {return *this*(1/std::max(1.e-14,length()));}
    Vec cap(double hi) const {return *this*std::min(1.,hi/std::max(length(),1.e-14));}
};
using P=Vec;
constexpr P UP{0,0,1};
struct Quat {
    double w=1;
    P v{};
    Quat operator*(Quat b) const {return {w*b.w-v.dot(b.v),b.v*w+v*b.w+v.cross(b.v)};}
    Quat plus(Quat slope,double dt) const {
        Quat q{w+slope.w*dt,v+slope.v*dt};
        double f=1/std::sqrt(q.w*q.w+q.v.dot(q.v));
        return {q.w*f,q.v*f};
    }
    P rot(P p) const {return p+v.cross(p*w+v.cross(p))*2.;}
    P inv(P p) const {return Quat{w,v*(-1)}.rot(p);}
};

struct State {P pos,vel; Quat att; P omega; double thrust=G;};
struct Env {P wind;double kt,kw,drag;};
struct Cmd {double thrust;P omega;};
constexpr P inertia{.010,.011,.018};
inline State derivative(const State& a,const Cmd& cmd,const Env& e) {
    P w=a.omega;
    P angmom{inertia.x*w.x,inertia.y*w.y,inertia.z*w.z};
    // Bounded body torque for first-order rate tracking, including gyroscopic coupling.
    P desired=(cmd.omega-w)*(1./e.kw);
    P tau=P{desired.x*inertia.x,desired.y*inertia.y,desired.z*inertia.z}.cap(1.6);
    P net=tau-w.cross(angmom);
    P accel=a.att.rot(UP)*a.thrust-UP*G+(e.wind-a.vel)*e.drag;
    return {a.vel,accel,a.att*Quat{0,w*.5},{net.x/inertia.x,net.y/inertia.y,net.z/inertia.z},
            (cmd.thrust-a.thrust)/e.kt};
}
inline State increment(const State& a,const State& d,double h) {
    return {a.pos+d.pos*h,a.vel+d.vel*h,a.att.plus(d.att,h),a.omega+d.omega*h,
            a.thrust+h*d.thrust};
}
inline State step(const State& a,const Cmd& cmd,const Env& e,double h) {
    State mid=increment(a,derivative(a,cmd,e),.5*h);
    return increment(a,derivative(mid,cmd,e),h);
}

struct Gate { P center,normal; };
struct Course {array<Gate,N> gate;};
struct Crossing {double fraction;bool inside;};
inline Crossing cross(P a,P b,const Gate& g) {
    P p=a-g.center,q=b-g.center;
    double before=p.dot(g.normal),after=q.dot(g.normal);
    if(!(before<0 && after>=0))return {-1,false};
    double f=before/(before-after);
    P x=p+(q-p)*f;
    return {f,std::abs(x.z)<.625 && std::abs(x.dot(UP.cross(g.normal)))<.625};
}

// Hermite segment with zero endpoint accelerations.
struct Ref {P p,v,a;};
struct Poly {
    P start,linear,c3,c4,c5;
    int ticks;
    Ref at(double t) const {
        double inv=1./(ticks*DT);
        double u=std::clamp(t*inv,0.,1.);
        P p=start+linear*u+(c3+(c4+c5*u)*u)*(u*u*u);
        P v=(linear+(c3*3+(c4*4+c5*(5*u))*u)*(u*u))*inv;
        P a=(c3*6+(c4*12+c5*(20*u))*u)*(u*inv*inv);
        return {p,v,a};
    }
};
constexpr array<double,6> pace{3.5,4.5,5.5,6.5,7.5,8.5};
inline Poly plan(const Gate& a,const Gate& b,int k) {
    P d=b.center-a.center;
    int ticks=std::max(15,int(std::lround(d.length()/pace.at(k)/DT)));
    P u=a.normal*(3*ticks*DT),v=b.normal*(3*ticks*DT);
    return {a.center,u,d*10-u*6-v*4,d*(-15)+u*8+v*7,d*6-(u+v)*3,ticks};
}

inline Cmd command(const State& x,const Poly& path,double t) {
    Ref r=path.at(t);
    P ahead=path.at(t+.090).a;
    P a=(r.p-x.pos)*23+(r.v-x.vel)*8.2+ahead+r.v*.12+UP*G;
    a.z=std::max(3.,a.z);
    P zb=x.att.inv(a.unit());
    P rate=UP.cross(zb)*17;
    return {std::clamp(a.length(),1.,25.),rate.cap(7.)};
}

struct Stage {
    array<Poly,6> path;
    array<double,6> load;
    int bin;
};
using Plans=array<Stage,N>;
inline Plans prepare(const Course& course) {
    constexpr array<double,7> edges{.68,.80,.94,1.08,1.25,1.50,1.9};
    Plans stages{};
    for(int i=0;i<N;i++) {
        auto& s=stages[i];
        for(int k=0;k<6;k++) {
            auto& p=s.path[k];
            p=plan(course.gate[i],course.gate[(i+1)%N],k);
            double peak=0;
            for(int j=0;j<=20;j++) {
                P a=p.at(DT*p.ticks*j/20.).a;
                double load=std::max({(a+UP*G).length()/25.,-a.z/7.,std::hypot(a.x,a.y)/17.});
                peak=std::max(peak,load);
            }
            s.load[k]=peak;
        }
        s.bin=int(std::upper_bound(edges.begin(),edges.end(),s.load[3])-edges.begin());
    }
    return stages;
}
