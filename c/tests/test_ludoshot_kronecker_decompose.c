/* LudoShot Kronecker DECOMPOSITION gate — RED-first (the inverse of ludo_kronecker_fold).
 *
 * ludo_kronecker_fold forms We = W_shared + sum A(x)B and computes; THIS gate does the inverse —
 * given a full weight M [O,K], recover the Kronecker structure M ~= W_shared + sigma·A(x)B so the
 * owner's compression (shared bulk + tiny corrections) can be applied to a REAL expert weight.
 *
 * Method (grounded in the Kronecker index algebra): reshape M [ma*mb, ka*kb] into
 *   M4[i*ka+j, i2*kb+j2] = M[i*mb+i2, j*kb+j2]      (M4 is [ma*ka, mb*kb])
 * then M ~= sigma · A(x)B  <=>  M4 ~= sigma · u (x)v  with u=vec(A), v=vec(B) — a RANK-1
 * approximation of M4, recovered by power iteration (u <- M4 v, v <- M4^T u, normalize). Reshape
 * u -> A[ma,ka], v -> B[mb,kb]. The residual M - sigma·A(x)B is the part W_shared / further terms
 * must carry.
 *
 * Truth established here: on a weight that IS sigma·A(x)B (pure Kronecker), the decomposition
 * recovers A, B up to scale with near-zero reconstruction error — proving the rank-1 Kronecker
 * recovery is correct before applying it to a real (lossy) IQ3 expert. RED because
 * ludo_kronecker_decompose does not exist yet.
 */
#define QWEN38_NO_MAIN
#include "../qwen38.c"
#include <string.h>
#include <math.h>

static int fails = 0;
#define CHECK(cond, fmt, ...) do { if(!(cond)){ fails++; \
    fprintf(stderr, "%s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } } while(0)

/* Contract (impl in qwen38_core.h via ../qwen38.c): recover A[ma,ka], B[mb,kb] + scale from a
 * full weight M [ma*mb, ka*kb] whose dominant structure is sigma·A(x)B. Returns reconstruction
 * relative error ||M - s·A(x)B|| / ||M||. */
double ludo_kronecker_decompose(const float *M, int ma, int ka, int mb, int kb,
                                float *A, float *B, double *scale);

static void kron(const float *A, int ma, int ka, const float *B, int mb, int kb, float *dst) {
    for (int i=0;i<ma;i++) for (int j=0;j<ka;j++) { float a=A[i*ka+j];
        for (int i2=0;i2<mb;i2++) for (int j2=0;j2<kb;j2++)
            dst[(i*mb+i2)*(ka*kb) + (j*kb+j2)] = a*B[i2*kb+j2]; }
}

static void test_recovers_pure_kronecker(void) {
    const int ma=32, ka=64, mb=16, kb=32, O=ma*mb, K=ka*kb;   /* [512,2048] */
    float *A=malloc(ma*ka*sizeof(float)), *B=malloc(mb*kb*sizeof(float));
    float *M=malloc((size_t)O*K*sizeof(float)), *Mrec=malloc((size_t)O*K*sizeof(float));
    for(int i=0;i<ma*ka;i++) A[i]=sinf(0.3f*(float)i)*0.5f+0.1f;     /* structured, not random */
    for(int i=0;i<mb*kb;i++) B[i]=cosf(0.25f*(float)i)*0.4f+0.2f;
    kron(A,ma,ka,B,mb,kb,M);                                          /* M = A(x)B (scale 1) */

    float *Ar=malloc(ma*ka*sizeof(float)), *Br=malloc(mb*kb*sizeof(float));
    double scale=0;
    double err=ludo_kronecker_decompose(M,ma,ka,mb,kb,Ar,Br,&scale);

    /* reconstruction: M ~= scale·Ar(x)Br with near-zero error on pure Kronecker input */
    kron(Ar,ma,ka,Br,mb,kb,Mrec);
    double num=0,den=0;
    for(int i=0;i<O*K;i++){ double d=M[i]-scale*Mrec[i]; num+=d*d; den+=(double)M[i]*M[i]; }
    double relerr = den>0 ? sqrt(num/den) : 0;
    CHECK(err < 1e-3, "decompose must report near-zero reconstruction error on pure Kronecker, got %g", err);
    CHECK(relerr < 1e-3, "recovered scale·A(x)B must reconstruct M (relerr %g)", relerr);
    CHECK(scale > 0, "scale must be positive (%g)", scale);

    free(A);free(B);free(M);free(Mrec);free(Ar);free(Br);
}

int main(void) {
    test_recovers_pure_kronecker();
    if (fails) { fprintf(stderr, "test_ludoshot_kronecker_decompose: %d FAILURE(S)\n", fails); return 1; }
    printf("test_ludoshot_kronecker_decompose: ok\n");
    return 0;
}