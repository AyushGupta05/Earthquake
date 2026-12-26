// Optional accelerator. File format is checked before crossing the Python boundary.
#include <cstddef>
#include <cmath>
extern "C" int numeric_forest(int n,int k,int trees,int nodes,
        const double* x,const int* root,const double* table,double base,double* result) {
    if (n<=0 || k<=0 || nodes<=0 || trees<=0 || !std::isfinite(base)) return 1;
    for (int row=0;row<n;++row) {
        const double* input=x+std::size_t(row)*k;
        double value=base;
        for (int j=0;j<trees;++j) {
            int id=root[j];
            for (;;) {
                if (id<0 || id>=nodes) return 2;
                const double* node=table+4*std::size_t(id);
                int col=static_cast<int>(node[0]);
                if (col==-1) { value+=node[1]; break; }
                if (col<0 || col>=k) return 3;
                int next=static_cast<int>(node[input[col]<=node[1] ? 2:3]);
                if (next<=id) return 4;
                id=next;
            }
        }
        result[row]=value;
    }
    return 0;
}
