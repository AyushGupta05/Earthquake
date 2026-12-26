// P68. One clipped cut per crossing. Reuse the exact P36 design CDF primitive.
#include "uncross.cpp"
#include <cstdint>
#include <limits>

namespace {
// Cost of raising a prediction from a to b in one band of constant price weight.
// Both endpoints are finite. The separately recorded atom may coincide with T.
double increase(const Pricing& law, std::size_t i, double a, double b, double s) {
    const double* r=law.row+4*i;
    const double w=r[0], y=r[1], f=r[2];
    const bool above=a>=law.t;
    double low=1.-s, high=s/law.pi;
    double obs=law.v*w*(low+(y>=law.t?high:0.));
    std::size_t h=i*(law.k+1);
    double integral=law.integral(h,b)-law.integral(h,a);
    return obs*(std::abs(b-y)-std::abs(a-y))
        +(1.-law.v)*w*(2.*(low+(above?high:0.))*integral
                          -(low+high*(above?1.+f:1.-f))*(b-a));
}

int pass(int n,int d,const double* x,const std::int32_t* order,
         int g,const double* pts,std::int32_t* index,
         double* out,const Pricing* law,const double* edge) {
    if(n<1 || d<1 || g<1) return 1;
    std::size_t rows=n,cols=d;
    try {
        std::vector<double> frame(rows*cols),deltas(g+1);
        for(std::size_t j=0;j<cols;++j)
            for(std::size_t i=0;i<rows;++i) frame[j*rows+i]=x[i*cols+j];
        for(std::size_t pair=0;pair<cols*(cols-1)/2;++pair) {
            int l=order[2*pair],r=order[2*pair+1];
            if(l<0 || l>=r || r>=d) return 2;
            double* left=frame.data()+l*rows;
            double* right=frame.data()+r*rows;
            if(law) {
                std::fill(deltas.begin(),deltas.end(),0.);
                double s=.5*(edge[l+1]+edge[r]);
                for(std::size_t i=0;i<rows;++i) if(left[i]>right[i]) {
                    double a=right[i];
                    // deltas[j] measures the change between two successive cuts.
                    int j=static_cast<int>(std::upper_bound(pts,pts+g,a)-pts);
                    while(j<g && pts[j]<left[i]){
                        deltas[j]+=increase(*law,i,a,pts[j],s);
                        a=pts[j++];
                    }
                    deltas[j]+=increase(*law,i,a,left[i],s);
                }
                int first=s<1.?0:static_cast<int>(std::lower_bound(pts,pts+g,law->t)-pts)+1;
                double cost=0.,smallest=0.;
                int best=first;
                for(int j=first;j<=g;++j) {
                    cost+=deltas[j];
                    if(!std::isfinite(cost)) return 3;
                    if(cost<smallest){smallest=cost;best=j+1;}
                }
                index[pair]=best;
            }
            int j=index[pair];
            if(j<0 || j>g+1) return 4;
            for(std::size_t i=0;i<rows;++i) if(left[i]>right[i]){
                double z=j==0?right[i]:j==g+1?left[i]:std::clamp(pts[j-1],right[i],left[i]);
                left[i]=right[i]=z;
            }
        }
        for(std::size_t j=0;j<cols;++j)
            for(std::size_t i=0;i<rows;++i) out[i*cols+j]=frame[j*rows+i];
    } catch(...) {return 5;}
    return 0;
}
}

extern "C" int cut_fit(int n,int d,int k,double width,double origin,double t,
        double mix,double prior,const double* cdf,const double* area,const double* row,
        const double* x,const double* edge,const std::int32_t* order,
        int g,const double* pts,std::int32_t* index,double* out){
    if(k<=0 || width<=0. || prior<=0.) return 6;
    Pricing law{k,width,origin,t,mix,prior,cdf,area,row};
    return pass(n,d,x,order,g,pts,index,out,&law,edge);
}

extern "C" int cut_use(int n,int d,const double* x,const std::int32_t* order,
        int g,const double* pts,std::int32_t* index,double* out){
    return pass(n,d,x,order,g,pts,index,out,nullptr,nullptr);
}
