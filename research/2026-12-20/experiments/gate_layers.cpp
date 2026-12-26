// Reuse exactly the previous numerical objective. Only the pair order changes.
#include "uncross.cpp"
#include <cstdint>

namespace {
int schedule(int n,int d,double t,const double* x,const std::int32_t* pairs,
             const double* edge,const Pricing* law,double* gates,double* counts,double* out){
    if(n<1 || d<1) return 1;
    std::size_t rows=n, cols=d;
    try {
        std::vector<double> band(rows*cols);
        std::vector<Segment> unused;
        for(std::size_t h=0;h<2;++h){
            for(std::size_t c=0;c<cols;++c)
                for(std::size_t i=0;i<rows;++i)
                    band[c*rows+i]=h?std::max(t,x[i*cols+c]):std::min(t,x[i*cols+c]);
            for(std::size_t pair=0;pair<cols*(cols-1);pair+=2){
                int a=pairs[pair],b=pairs[pair+1];
                if(a<0 || b>=d || a>=b) return 2;
                double* left=band.data()+rows*a;
                double* right=band.data()+rows*b;
                std::size_t key=(h*cols+a)*cols+b;
                if(law){
                    double count=0.;
                    gates[key]=law->best(left,right,rows,.5*(edge[a+1]+edge[b]),h!=0,true,unused,count);
                    counts[key]=count;
                }
                double p=gates[key];
                if(!(p==0. || p==1.)) return 3;
                for(std::size_t i=0;i<rows;++i) if(left[i]>right[i]){
                    double z=std::clamp(right[i]+p*(left[i]-right[i]),right[i],left[i]);
                    left[i]=right[i]=z;
                }
            }
            for(std::size_t c=0;c<cols;++c) for(std::size_t i=0;i<rows;++i){
                double u=band[c*rows+i];
                if(!h) out[i*cols+c]=u;
                else out[i*cols+c]+=(u-t);
            }
        }
    }catch(...){return 4;}
    return 0;
}
}

extern "C" int schedule_fit(int n,int d,int k,double width,double origin,double t,
        double mix,double prior,const double* cdf,const double* area,const double* row,
        const double* x,const double* edge,const std::int32_t* pairs,
        double* gates,double* counts,double* out){
    if(k<=0 || width<=0. || prior<=0.) return 5;
    Pricing law{k,width,origin,t,mix,prior,cdf,area,row};
    return schedule(n,d,t,x,pairs,edge,&law,gates,counts,out);
}

extern "C" int schedule_use(int n,int d,double t,const double* x,const std::int32_t* pairs,
                            double* gates,double* out){
    return schedule(n,d,t,x,pairs,nullptr,nullptr,gates,nullptr,out);
}
