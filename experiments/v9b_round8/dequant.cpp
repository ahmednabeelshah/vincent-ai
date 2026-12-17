// Single-rounding int8 -> FP32 row scaling. No worker pool or ISA requirement.
#include <cstdint>
#include <cstddef>
#if defined(__x86_64__)
#include <immintrin.h>
#define VARIANT(name,isa) __attribute__((target(isa))) static void name
#define LOOP(N, LOAD, CONVERT, MUL, SET, STORE) \
  for (; j+N<=cols; j+=N) { \
    auto x = LOAD; auto f = CONVERT; STORE(out+j, MUL(f, SET(s))); \
  }
VARIANT(wide,"avx512f,avx512bw")(const int8_t* q,float s,float* out,size_t cols){
  size_t j=0;
  LOOP(16,_mm_loadu_si128((const __m128i*)(q+j)),
       _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(x)),_mm512_mul_ps,_mm512_set1_ps,_mm512_storeu_ps)
  for(;j<cols;++j) out[j]=float(q[j])*s;
}
VARIANT(medium,"avx2")(const int8_t* q,float s,float* out,size_t cols){
  size_t j=0;
  LOOP(8,_mm_loadl_epi64((const __m128i*)(q+j)),
       _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(x)),_mm256_mul_ps,_mm256_set1_ps,_mm256_storeu_ps)
  for(;j<cols;++j) out[j]=float(q[j])*s;
}
#endif
extern "C" int lanes(){
#if defined(__x86_64__)
  if(__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")) return 16;
  if(__builtin_cpu_supports("avx2")) return 8;
#endif
  return 1;
}
extern "C" void decode(const int8_t* q,const float* scales,float* out,size_t rows,size_t cols,int request){
  int width=lanes();
  for(size_t i=0;i<rows;++i,q+=cols,out+=cols){
    float s=scales[i];
#if defined(__x86_64__)
    if(width==16 && request==16){wide(q,s,out,cols);continue;}
    if(__builtin_cpu_supports("avx2") && request==8){medium(q,s,out,cols);continue;}
#endif
    for(size_t j=0;j<cols;++j) out[j]=float(q[j])*s;
  }
}
