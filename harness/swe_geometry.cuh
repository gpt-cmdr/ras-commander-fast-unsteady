// Scratch-only experiment inserted immediately after k_midpoints in the CUDA engine.
// Uses real immutable mesh arrays, different synthetic binary64 states for each storm.
#define CHECK_GEOM(call) do { auto e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s failed at %d: %s\n", #call, __LINE__, cudaGetErrorString(e)); \
    std::fflush(stderr); std::_Exit(2); } } while (0)
__global__ void make_states(int n, double* v, double* a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        v[i] = double(int((unsigned(i)*1664525U + 1013904223U) % 4093U) - 2046) / 1024.0;
        a[i] = i % 5 == 0 ? 0.0 : 1.0;
    }
}
template<int B>
__global__ void batched_midpoints(DevMesh m, const double* v, const double* a, double* out) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= m.F) return;
    const double nx = m.normal[2*f], ny = m.normal[2*f+1];
    int bside = m.boundary_side[f];
    int idx[6];
    double coef[6];
    #pragma unroll
    for (int i=0;i<6;i++) {
        idx[i]=m.tangent_face[6*f+i];
        coef[i]=m.tangent_coef[6*f+i];
    }
    #pragma unroll 1
    for (int b=0;b<B;b++) {
        int off=b*m.F;
        const double vn=v[off+f];
        double t[2];
        #pragma unroll
        for (int s=0;s<2;s++) {
            double dot=0;
            #pragma unroll
            for (int i=2;i>=0;i--) dot += coef[s*3+i] * v[off+idx[s*3+i]];
            t[s]=dot;
        }
        if (bside>=0) t[0]=t[1]=t[bside];
        else if (a[off+f]>0.0) t[0]=t[1]=(t[0]+t[1])*0.5;
        #pragma unroll
        for (int s=0;s<2;s++) {
            out[4*(off+f)+2*s] = vn*nx-t[s]*ny;
            out[4*(off+f)+2*s+1] = vn*ny+t[s]*nx;
        }
    }
}
__global__ void mismatch_count(int n, const double* ref, const double* x, unsigned* mismatches) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n && (!isfinite(x[i]) || __double_as_longlong(ref[i])!=__double_as_longlong(x[i])))
        atomicAdd(mismatches,1U);
}
template<int B> void experiment(DevMesh m,cudaStream_t stream) {
    int n=B*m.F, blocks=blocks_for(m.F);
    double* mem=nullptr;
    CHECK_GEOM(cudaMalloc(&mem,size_t(n)*10*sizeof(double)));
    double *v=mem, *a=v+n, *ref=a+n, *output=ref+4*n;
    unsigned* count;
    CHECK_GEOM(cudaMalloc(&count,sizeof(unsigned)));
    CHECK_GEOM(cudaMemsetAsync(count,0,sizeof(unsigned),stream));
    make_states<<<blocks_for(n),BLOCK,0,stream>>>(n,v,a);
    auto run=[&](bool lockstep){
        if (lockstep) batched_midpoints<B><<<blocks,BLOCK,0,stream>>>(m,v,a,output);
        else for (int i=0;i<B;i++)
            k_midpoints<<<blocks,BLOCK,0,stream>>>(m,v+i*m.F,a+i*m.F,nullptr,ref+4*i*m.F,0,{nullptr,m.F});
        CHECK_GEOM(cudaPeekAtLastError());
    };
    run(false); run(true);
    mismatch_count<<<blocks_for(4*n),BLOCK,0,stream>>>(4*n,ref,output,count);
    unsigned bad=0;
    CHECK_GEOM(cudaMemcpyAsync(&bad,count,sizeof(unsigned),cudaMemcpyDeviceToHost,stream));
    CHECK_GEOM(cudaStreamSynchronize(stream));
    if (bad) { std::fprintf(stderr,"mismatches=%u\n",bad);std::_Exit(3); }
    cudaEvent_t t0,t1;
    CHECK_GEOM(cudaEventCreate(&t0)); CHECK_GEOM(cudaEventCreate(&t1));
    auto time=[&](bool fused) {
        CHECK_GEOM(cudaEventRecord(t0,stream));
        for (int k=0;k<8;k++) run(fused);
        CHECK_GEOM(cudaEventRecord(t1,stream));
        CHECK_GEOM(cudaEventSynchronize(t1));
        float ms;
        CHECK_GEOM(cudaEventElapsedTime(&ms,t0,t1));
        return ms/8;
    };
    for (int rep=0;rep<11;++rep) {
        double a=time(rep%2), b=time(!(rep%2));
        if (rep%2) std::swap(a,b);
        std::fprintf(stderr,"GEOM,%d,%d,%d,%d,%u,%.9f,%.9f,%.6f\n",m.F,B,rep,4*n,bad,a,b,a/b);
    }
    CHECK_GEOM(cudaFree(count)); CHECK_GEOM(cudaFree(mem));
    CHECK_GEOM(cudaEventDestroy(t0)); CHECK_GEOM(cudaEventDestroy(t1));
}
void measure_geometry(DevMesh m,cudaStream_t stream) {
    experiment<1>(m,stream); experiment<4>(m,stream); experiment<8>(m,stream);
    std::fflush(stderr);
    std::_Exit(0); // This process is solely the benchmark. No solve or output follows.
}
