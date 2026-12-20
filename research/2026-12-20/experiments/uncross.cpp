// P36. Gates in decreasing order of separation, acting independently on two portions.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace {
struct Segment {
    double a,b,dm,dh,atom,label;
    const double *cdf;
};
struct Pricing {
    int k;
    double width,origin,t,v,pi;
    const double *cdf,*area,*row;

    double integral(std::size_t h,double z) const {
        double x=std::clamp((z-origin)/width,0.,static_cast<double>(k));
        int j=std::min(k-1,static_cast<int>(x));
        double b=x-j;
        return area[h+j]+width*b*(cdf[h+j]+.5*b*(cdf[h+j+1]-cdf[h+j]))
                +std::max(0.,z-(origin+width*k));
    }

    double best(const double* x,const double* y,std::size_t n,double s,bool above,
                bool simple,std::vector<Segment>& moves,double& count) const {
        moves.clear();
        double change=0.;
        // x > y on a crossing. Vary the shared action from y to x.
        double l=1.-s, u=s/pi;
        for(std::size_t i=0;i<n;++i){
            if(x[i]<=y[i] || row[i*4]==0.) continue;
            double a=y[i], b=x[i]-a;
            double w=row[4*i], label=row[4*i+1], f=row[4*i+2];
            std::size_t h=i*(k+1);
            double atom=v*w*(l+(label>=t?u:0.));
            double density=(1.-v)*w;
            // The two constants combine the continuous slope into dm F + dh.
            double dm=2.*density*(l+(above?u:0.));
            double dh=-density*(l+u*(above?1.+f:1.-f));
            if(simple){
                change+=atom*(std::abs(x[i]-label)-std::abs(a-label))
                     +dm*(integral(h,x[i])-integral(h,a))+dh*b;
            } else moves.push_back({a,b,dm*b,dh*b,atom*b,label,cdf+h});
            count+=1.;
        }
        // When the right service has only the pure-high price, a tie among
        // lower portions is invisible to it. Keep the left service intact.
        if(!above && s==1.) return 1.;
        if(simple) return change<0.?1.:0.;
        if(moves.empty()) return .5;
        // Atom knots are passed separately to avoid subtracting nearly equal costs.
        return -1.;
    }
};
// The exact subgradient at a probe. Any minimizer suffices, even when nonunique.
double slope(const Pricing& law,const std::vector<Segment>& moves,double share){
    double total=0.;
    for(const auto& g:moves) {
        double z=g.a+g.b*share;
        double x=std::clamp((z-law.origin)/law.width,0.,static_cast<double>(law.k));
        int j=std::min(law.k-1,static_cast<int>(x));
        double f=g.cdf[j]+(x-j)*(g.cdf[j+1]-g.cdf[j]);
        total+=g.dm*f+g.dh+(z>g.label || (z==g.label && share<1.)?g.atom:-g.atom);
    }
    return total;
}

int run(int n,int d,double t,const double* x,const double* edge,const Pricing* model,
        int simple,double* gates,double* totals,double* out) {
    if(n<=0 || d<=0) return 1;
    try {
        std::size_t rows=n, cols=d, len=cols*rows;
        std::vector<double> band(len);
        std::vector<Segment> segments;
        segments.reserve(n);
        for(int h=0;h<2;++h){
            for(std::size_t c=0;c<cols;++c)
                for(std::size_t i=0;i<rows;++i)
                    band[c*rows+i]=h?std::max(t,x[i*cols+c]):std::min(t,x[i*cols+c]);
            for(int width=d-1;width>=1;--width){
                for(int a=0;a+width<d;++a){
                    int b=a+width;
                    double* left=band.data()+rows*a;
                    double* right=band.data()+rows*b;
                    std::size_t key=(h*cols+a)*cols+b;
                    if(model){
                        double count=0.;
                        double rate=model->best(left,right,rows,.5*(edge[a+1]+edge[b]),
                                                h!=0,simple!=0,segments,count);
                        if(rate<0.){
                            double low=0., high=1.;
                            if(slope(*model,segments,0.)>=0.) rate=0.;
                            else if(slope(*model,segments,1.)<=0.) rate=1.;
                            else {
                                for(int it=0;it<44;++it){
                                    double s=.5*(low+high);
                                    if(slope(*model,segments,s)<0.) low=s;
                                    else high=s;
                                }
                                rate=.5*(low+high);
                                if(rate>1.-1.e-13) rate=1.;
                            }
                        }
                        totals[key]=count;
                        gates[key]=rate;
                    }
                    double p=gates[key];
                    if(!(p>=0. && p<=1.)) return 2;
                    for(std::size_t i=0;i<rows;++i) if(left[i]>right[i]){
                        double z=std::clamp(right[i]+p*(left[i]-right[i]),right[i],left[i]);
                        left[i]=right[i]=z;
                    }
                }
            }
            for(std::size_t c=0;c<cols;++c) for(std::size_t i=0;i<rows;++i){
                double u=band[c*rows+i];
                if(!h) out[i*cols+c]=u;
                else out[i*cols+c]+=(u-t);
            }
        }
    } catch(...) {return 3;}
    return 0;
}
}

extern "C" int learn_gates(int n,int d,int k,double width,double origin,double t,
        double mix,double prior,const double* cdf,const double* area,const double* row,
        const double* x,const double* edges,int simple,double* gates,double* totals,double* out){
    if(k<=0 || width<=0. || prior<=0.) return 4;
    Pricing law{k,width,origin,t,mix,prior,cdf,area,row};
    return run(n,d,t,x,edges,&law,simple,gates,totals,out);
}

extern "C" int use_gates(int n,int d,double t,const double* x,double* gates,double* out){
    return run(n,d,t,x,nullptr,nullptr,0,gates,nullptr,out);
}
