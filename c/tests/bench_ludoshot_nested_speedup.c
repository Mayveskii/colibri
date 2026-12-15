/* LudoShot nested-recursion decode-win benchmark — the data-reduction -> speedup mechanism, measured.
 *
 * The nested fractal fold (ludoshot_fold_nested) computes only the MARKED output-row leaves; the
 * work is proportional to the marked fraction, not the full axis. Decode is NVMe-byte-bound (time
 * ~ bytes moved), so cutting the marked fraction cuts the decode time ~proportionally -> the boost.
 * This measures it: nested fold at coverage C vs the full engine-kernel matmul, speedup ~ 1/C,
 * bit-exact on the marked rows. Amdahl-projects the end-to-end decode tok/s (expert matmul ~86% of
 * decode, base ~5 tok/s) so the mechanism is shown in real tok/s terms, not just matmul ms.
 */
#define QWEN38_NO_MAIN
#include "../qwen38.c"
#include <string.h>
#include <math.h>
#include <time.h>

static double wall_ms(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts);
    return ts.tv_sec*1e3+ts.tv_nsec/1e6; }
static void fill_f32(Q38Weight *w,int rows,int cols,float base){
    memset(w,0,sizeof(*w)); w->kind=Q38_WEIGHT_F32; w->rows=rows; w->cols=cols;
    w->elements=(int64_t)rows*cols; w->data=malloc((size_t)rows*cols*sizeof(float));
    for(int i=0;i<rows*cols;i++)((float*)w->data)[i]=base+0.0007f*(float)i; w->owns_data=1;
}

int main(void){
    const int O=2048, K=2048, depth=3;          /* 2^3 = 8 leaves of 256 rows — large leaves so the
                                                 * per-call q38_weight_matmul overhead does not dominate
                                                 * (depth=8 / 8-row leaves was overhead-bound: 256 calls) */
    Q38Weight w; fill_f32(&w,O,K,0.3f);
    float *h=malloc((size_t)K*sizeof(float)), *y_full=malloc((size_t)O*sizeof(float)),
          *y_fold=malloc((size_t)O*sizeof(float));
    for(int i=0;i<K;i++)h[i]=0.03f*(float)(i%11);
    const int REPS=30;

    double best_full=1e18;
    for(int r=0;r<REPS;r++){ double t0=wall_ms(); q38_weight_matmul(y_full,h,&w,1,K,O);
        double dt=wall_ms()-t0; if(dt<best_full)best_full=dt; }

    printf("LudoShot nested-recursion decode-win benchmark — weight %dx%d, depth=%d (8 leaves of 256 rows)\n",O,K,depth);
    printf("decode NVMe-byte-bound; expert matmul ~86%% of decode; base ~5 tok/s\n\n");
    printf("%-9s | %-9s | %-8s | %-9s | %s\n","coverage","fold ms","speedup","bitexact","proj decode tok/s");

    const double AMDAHL=0.86, BASE=5.0;
    int covs[]={1,2,4,8};                        /* marked leaves: 1/2/4/8 of 8 (large 256-row leaves) */
    for(unsigned c=0;c<sizeof covs/sizeof covs[0];c++){
        int marked_leaves=covs[c];
        unsigned mark=0; for(int i=0;i<marked_leaves;i++) mark|=(1u<<i);   /* first N leaves */
        double C=(double)marked_leaves/(double)(1<<depth);
        double best=1e18; LudoShotNvmeMeter m={0};
        for(int r=0;r<REPS;r++){ memset(y_fold,0,(size_t)O*sizeof(float));
            double t0=wall_ms(); ludoshot_fold_nested(&w,h,y_fold,0,O,depth,mark,&m);
            double dt=wall_ms()-t0; if(dt<best)best=dt; }
        double speedup=best_full/best;
        int exact=1; int leaf_rows=O/(1<<depth);
        for(int i=0;i<marked_leaves;i++) for(int r=i*leaf_rows;r<(i+1)*leaf_rows;r++)
            if(memcmp(&y_fold[r],&y_full[r],sizeof(float))){exact=0;break;}
        double proj=BASE/(1.0-AMDAHL+AMDAHL/speedup);
        printf("C=%-7.3f | %-9.3f | %-8.2fx | %-9s | %.2f tok/s\n",C,best,speedup,exact?"YES":"NO",proj);
    }
    free(w.data);free(h);free(y_full);free(y_fold);
    return 0;
}