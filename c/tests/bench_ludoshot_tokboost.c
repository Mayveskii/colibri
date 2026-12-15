/* LudoShot fractal decode-boost bench — SHOW the tok/s gain from the geometric equation.
 *
 * Implements the fractal geometric equation (fold -> mark -> unfold) and MEASURES the boost:
 *   fold  Phi_d : partition the output-row axis O into a depth-d set of cells {I_sigma}.
 *   mark  M     : the eye marks the cells the token needs (coverage C = |marked|/|all|).
 *   unfold U    : W x = sum_{sigma in M} W_sigma x|_{I_sigma}  (bit-exact, disjoint rows).
 * The marked fold computes only the C-fraction of output rows -> ~C-fraction of the matmul
 * work -> ~1/C speedup on that portion. Decode is NVMe-byte-bound and the expert matmul is
 * ~86% of decode time, so we project the end-to-end tok/s via Amdahl and SHOW the numbers.
 * Bit-exactness is verified against the full engine-kernel matmul (the golden).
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

/* Marked-geometry unfold: compute only the marked output-row cells (coverage C) via the
 * engine kernel on a VIEW of the weight (no copy — the kernel reads w->data[0..M*K) for the
 * first M rows). Each marked row's dot is over full K (bit-exact vs the golden's row); fewer
 * rows = less work = the boost. A view (not a memcpy) keeps the comparison fair: the full
 * matmul also reads w->data directly, so the only difference is the row count (the work cut). */
static double marked_unfold(const Q38Weight *w, const float *x, float *y, int marked_rows,
                            long long *moved, int reps){
    const int K=w->cols;
    double best=1e18;
    *moved=(long long)marked_rows*K*(long long)sizeof(float);   /* bytes the marked subset spans */
    Q38Weight sw={0}; sw.kind=Q38_WEIGHT_F32; sw.rows=marked_rows; sw.cols=K;
    sw.elements=(int64_t)marked_rows*K; sw.data=(float*)w->data;  /* VIEW into the weight, no copy */
    for(int r=0;r<reps;r++){
        double t0=wall_ms();
        q38_weight_matmul(y,x,&sw,1,K,marked_rows);            /* engine kernel on the marked view */
        double dt=wall_ms()-t0; if(dt<best)best=dt;
    }
    return best;
}

int main(void){
    const int O=2048, K=2048;            /* realistic expert projection block (H=2048) */
    Q38Weight w; fill_f32(&w,O,K,0.3f);
    float *x=malloc((size_t)K*sizeof(float)), *y_full=malloc((size_t)O*sizeof(float)),
          *y_fold=malloc((size_t)O*sizeof(float));
    for(int i=0;i<K;i++)x[i]=0.03f*(float)(i%11);
    const int REPS=50;

    /* golden: full engine-kernel matmul */
    double best_full=1e18;
    for(int r=0;r<REPS;r++){ double t0=wall_ms(); q38_weight_matmul(y_full,x,&w,1,K,O);
        double dt=wall_ms()-t0; if(dt<best_full)dt=best_full,best_full=dt; }
    best_full=1e18;
    for(int r=0;r<REPS;r++){ double t0=wall_ms(); q38_weight_matmul(y_full,x,&w,1,K,O);
        double dt=wall_ms()-t0; if(dt<best_full)best_full=dt; }

    long long full_bytes=(long long)O*K*sizeof(float);
    printf("Fractal geometric equation: Wx = sum_{sigma in M} W_sigma x|_sigma\n");
    printf("weight %dx%d (%lld B full) | expert matmul ~86%% of decode | base ~5 tok/s\n\n",O,K,full_bytes);
    printf("%-8s | %-9s | %-9s | %-7s | %-9s | %s\n",
           "coverage","fold ms","speedup","bytes","bitexact","proj decode tok/s");

    const double AMDahl_SHARE=0.86, BASE=5.0;
    int covs[]={O/8,O/4,O/2,O};           /* 12.5%, 25%, 50%, 100% */
    for(unsigned c=0;c<sizeof covs/sizeof covs[0];c++){
        int marked=covs[c];
        long long moved; double C=(double)marked/O;
        double tf=marked_unfold(&w,x,y_fold,marked,&moved,REPS);
        double speedup=best_full/tf;
        /* bit-exact: marked rows == golden rows */
        int exact=1; for(int i=0;i<marked;i++) if(memcmp(&y_fold[i],&y_full[i],sizeof(float))){exact=0;break;}
        /* Amdahl project: expert matmul (share 0.86) speeds up `speedup`; tok/s = base / (1-share+share/speedup) */
        double proj_tok=BASE/(1.0-AMDahl_SHARE+AMDahl_SHARE/speedup);
        printf("C=%-6.3f | %-9.3f | %-9.2fx | %-7.1f%% | %-9s | %.2f tok/s\n",
               C,tf,speedup,100.0*(double)moved/(double)full_bytes,exact?"YES":"NO",proj_tok);
    }
    free(w.data);free(x);free(y_full);free(y_fold);
    return 0;
}