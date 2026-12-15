/* LudoShot fractal-geometry parameter sweep — measurement bench (not pass/fail).
 *
 * Digs the fractal geometry of block substitution: sweeps the output-row partition
 * (block count x coverage x depth) through ludoshot_fold_extract and reports, per config,
 * the DATA-REDUCTION (weight bytes moved / full bytes), the fold throughput, and a
 * bit-exactness check against the engine-kernel golden. The goal is to read off the
 * OPTIMAL partition parameters: the finest useful partition (most precise «брать только
 * нужное» extraction) before per-block overhead dominates.
 *
 * Grounded: decode is NVMe-byte-bound (~600-690 MB/s streaming dominates; matmul compute
 * negligible — see research/2026-12-12-fractal-cycle-log.md), so the lever is fewer weight
 * bytes moved. The fold-extract leaf is the engine kernel (q38_weight_matmul), row-wise
 * S-invariant → every partition is bit-identical to the full matrix's rows.
 */
#define QWEN38_NO_MAIN
#include "../qwen38.c"
#include <string.h>
#include <math.h>
#include <time.h>

static double wall_ms(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts);
    return ts.tv_sec*1e3 + ts.tv_nsec/1e6; }

static void fill_f32(Q38Weight *w,int rows,int cols,float base){
    memset(w,0,sizeof(*w));
    w->kind=Q38_WEIGHT_F32; w->rows=rows; w->cols=cols; w->elements=(int64_t)rows*cols;
    w->data=malloc((size_t)rows*cols*sizeof(float));
    for(int i=0;i<rows*cols;i++)((float*)w->data)[i]=base+0.0007f*(float)i;
    w->owns_data=1;
}

/* Sweep one (block_count, coverage) config over an O x K weight: partition the covered
 * output rows into `blocks` contiguous blocks, fold-extract them, measure bytes moved +
 * time + bit-exactness vs the full engine-kernel matmul. */
static void sweep_config(Q38Weight *w, const float *x, float *y_full, int O, int K,
                         int blocks, int covered_rows, int reps){
    long long full=(long long)O*K*(long long)sizeof(float);
    /* contiguous covered rows split into `blocks` blocks */
    int *lo=malloc(blocks*sizeof(int)), *hi=malloc(blocks*sizeof(int));
    int per=covered_rows/blocks;
    for(int b=0;b<blocks;b++){ lo[b]=b*per; hi[b]=(b==blocks-1)?covered_rows:(b+1)*per; }
    float *y=malloc((size_t)O*sizeof(float));
    LudoShotFoldMeter meter={0};
    double best=1e18; long long moved=0; int rows=0;
    for(int r=0;r<reps;r++){
        memset(y,0,(size_t)O*sizeof(float));
        double t0=wall_ms();
        rows=ludoshot_fold_extract(w,x,y,lo,hi,blocks,&meter);
        double dt=wall_ms()-t0; if(dt<best)best=dt;
        moved=meter.extracted_bytes;
    }
    /* bit-exact: covered rows equal the golden's rows */
    int exact=1;
    for(int i=0;i<covered_rows;i++)
        if(memcmp(&y[i],&y_full[i],sizeof(float))!=0){exact=0;break;}
    double reduction=100.0*(1.0-(double)moved/(double)full);
    double mbps=moved/1e6/(best/1e3);
    printf("  blocks=%2d covered=%3d/%2d rows | moved=%6lld B (%5.1f%% reduction) | %7.3f ms | %8.1f MB/s | bitexact=%s\n",
           blocks,covered_rows,O,moved,reduction,best,mbps,exact?"YES":"NO");
    free(lo);free(hi);free(y);
}

int main(int argc,char**argv){
    const int O=256, K=256;                 /* a realistic expert projection block */
    Q38Weight w; fill_f32(&w,O,K,0.3f);
    float *x=malloc((size_t)K*sizeof(float)), *y_full=malloc((size_t)O*sizeof(float));
    for(int i=0;i<K;i++)x[i]=0.03f*(float)(i%11);
    q38_weight_matmul(y_full,x,&w,1,K,O);   /* golden */
    long long full=(long long)O*K*(long long)sizeof(float);
    printf("LudoShot fractal-geometry sweep — weight %dx%d (%lld B full)\n",O,K,full);
    printf("decode is NVMe-byte-bound; data-reduction = fewer weight bytes moved.\n\n");

    printf("[coverage sweep — fixed 4 blocks]\n");
    int covs[]={O/8,O/4,O/2,3*O/4,O};
    for(unsigned c=0;c<sizeof covs/sizeof covs[0];c++) sweep_config(&w,x,y_full,O,K,4,covs[c],200);

    printf("\n[block-count sweep — fixed half coverage]\n");
    int bcs[]={1,2,4,8,16,32,64};
    for(unsigned b=0;b<sizeof bcs/sizeof bcs[0];b++) sweep_config(&w,x,y_full,O,K,bcs[b],O/2,200);

    printf("\n[depth proxy — nested partition: 1,2,4,8 blocks at quarter coverage]\n");
    int dbs[]={1,2,4,8};
    for(unsigned d=0;d<sizeof dbs/sizeof dbs[0];d++) sweep_config(&w,x,y_full,O,K,dbs[d],O/4,200);

    free_f32:;

    /* Joint NVMe+matmul on marked geometry: process the marked output-row blocks ONE AT A
     * TIME — each marked block is "pulled" (on-demand, as NVMe-resident weight would be) and
     * immediately matmul'd by the engine kernel, woven into one flow (not "load all weight,
     * then compute"). Reports the per-block joint: bytes pulled, cumulative reduction, matmul.
     * This is the «веса не нагружая ram своим драйвером» flow — only the marked subset is ever
     * moved, base (bytes) and matmul accelerate together. */
    printf("\n[joint on-demand NVMe+matmul — marked blocks pulled+computed one at a time]\n");
    {
        int O2=256,K2=256; Q38Weight w2; fill_f32(&w2,O2,K2,0.3f);
        float *x2=malloc((size_t)K2*sizeof(float)),*y2=malloc((size_t)O2*sizeof(float)),*yg=malloc((size_t)O2*sizeof(float));
        for(int i=0;i<K2;i++)x2[i]=0.03f*(float)(i%11);
        q38_weight_matmul(yg,x2,&w2,1,K2,O2);
        long long full=(long long)O2*K2*(long long)sizeof(float), pulled=0;
        int marked[]={0,64,128,192};           /* 4 marked blocks of 64 rows = 25% coverage */
        int nb=sizeof marked/sizeof marked[0];
        double t0=wall_ms();
        for(int b=0;b<nb;b++){
            int r0=marked[b],r1=r0+64,nrows=r1-r0;
            /* on-demand pull of ONLY this marked block (no full-weight RAM load) */
            float *blk=malloc((size_t)nrows*K2*sizeof(float));
            memcpy(blk,(const float*)w2.data+(long long)r0*K2,(size_t)nrows*K2*sizeof(float));
            pulled+=(long long)nrows*K2*(long long)sizeof(float);
            Q38Weight sw={0}; sw.kind=Q38_WEIGHT_F32; sw.rows=nrows; sw.cols=K2;
            sw.elements=(int64_t)nrows*K2; sw.data=blk;
            q38_weight_matmul(y2+r0,x2,&sw,1,K2,nrows);   /* matmul woven on the marked block */
            free(blk);
            printf("  block %d: pulled %6lld B (cum %lld B, %.1f%% reduction) | matmul rows [%d,%d) bitexact=%s\n",
                   b,(long long)nrows*K2*(long long)sizeof(float),pulled,
                   100.0*(1.0-(double)pulled/(double)full),r0,r1,
                   memcmp(y2+r0,yg+r0,64*sizeof(float))==0?"YES":"NO");
        }
        double dt=wall_ms()-t0;
        int exact=1; for(int i=0;i<256;i++) if(memcmp(y2+i,yg+i,sizeof(float))){exact=0;break;}
        printf("  JOINT total: pulled %lld B / full %lld B = %.1f%% reduction | %d blocks in %.3f ms | all-rows bitexact=%s\n",
               pulled,full,100.0*(1.0-(double)pulled/(double)full),nb,dt,exact?"YES":"NO");
        free(w2.data);free(x2);free(y2);free(yg);
    }

    /* mc (panel size) convergence: fixed covered rows (128), vary the block size mc
     * (rows per panel) -> blocks = coverage/mc. Throughput peaks where the engine kernel is
     * most efficient (L2-resident panel) before per-block overhead or cache pressure bites.
     * Topology predicted mc~256-512 rows (~256 KB packed) for the NVMe-sequential floor. */
    printf("\n[mc panel-size convergence — fixed 128 covered rows, vary block size]\n");
    {
        int O3=256,K3=256,cov=128; Q38Weight w3; fill_f32(&w3,O3,K3,0.3f);
        float *x3=malloc((size_t)K3*sizeof(float)),*y3=malloc((size_t)O3*sizeof(float));
        for(int i=0;i<K3;i++)x3[i]=0.03f*(float)(i%11);
        int mcs[]={16,32,64,128,256};
        for(unsigned m=0;m<sizeof mcs/sizeof mcs[0];m++){
            int mc=mcs[m]; if(mc>cov)continue;
            int nb=cov/mc; if(nb<1)nb=1;
            int *lo=malloc(nb*sizeof(int)),*hi=malloc(nb*sizeof(int));
            for(int b=0;b<nb;b++){lo[b]=b*mc;hi[b]=(b==nb-1)?cov:(b+1)*mc;}
            float *yy=malloc((size_t)O3*sizeof(float)); LudoShotFoldMeter mm={0};
            double best=1e18;
            for(int r=0;r<300;r++){memset(yy,0,(size_t)O3*sizeof(float));
                double t0=wall_ms(); ludoshot_fold_extract(&w3,x3,yy,lo,hi,nb,&mm);
                double dt=wall_ms()-t0; if(dt<best)best=dt;}
            printf("  mc=%3d rows/block | %2d blocks | moved %6lld B | %7.3f ms | %8.1f MB/s\n",
                   mc,nb,mm.extracted_bytes,best,mm.extracted_bytes/1e6/(best/1e3));
            free(lo);free(hi);free(yy);
        }
        free(w3.data);free(x3);free(y3);
    }

    free(w.data);free(x);free(y_full);
    return 0;
}