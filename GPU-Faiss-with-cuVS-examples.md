## Usage

The `use_cuvs=True` flag in GPU index configurations can be used to enable cuVS imeplementations for an index. Note that this flag is automatically set to True for supported index types if `-DFAISS_ENABLE_CUVS=ON` is set while building Faiss from source or with the `faiss-gpu-cuvs` conda package.

### Building a cuVS GPU index
The previous section explains the use of RMM to set a dynamic pool memory resource. Setting such an allocator for the device typically yields better search performance than using the default CUDA memory resource. The next step is to set the `use_cuvs` flag to `True` in the index configuration.

#### In C++: 
```
faiss::gpu::StandardGpuResources res;
faiss::gpu::GpuIndexIVFFlatConfig config;
config.use_cuvs = true;
faiss::gpu::GpuIndexIVFFlat index_gpu =
    faiss::gpu::GpuIndexIVFFlat(res, d, nlist, faiss::METRIC_L2, config);
```

#### In Python:
```
res = faiss.StandardGpuResources()
co = faiss.GpuIndexIVFFlatConfig()
co.use_cuvs = True
index_gpu = faiss.GpuIndexIVFFlat(res, ncols, nlist, faiss.METRIC_L2, co)
```
Once the index has been initialized with this config, all supported operations on the index, such as `add` and `search` can be done using regular GPU Faiss function calls. They are internally applied to the underlying cuVS index.

### Cloning a CPU index:
A similar flag exists for optionally creating a cuVS index while cloning a FAISS CPU index.
#### In C++:
```
faiss::gpu::GpuClonerOptions co;
co.use_cuvs = true;
index_gpu = faiss.GpuIndexIVFFlat(res, ncols, nlist, faiss.METRIC_L2, co)
index_gpu = faiss::gpu::index_cpu_to_gpu(
                res,
                0,
                &index_cpu,
                &co);
```
#### In Python:
```
co = faiss.GpuClonerOptions()
co.use_cuvs = True
index_gpu = faiss.index_cpu_to_gpu(res, 0, index_cpu, co)
```

### CAGRA + HNSW
In addition to faster search times on the GPU for a CAGRA index, a `GpuIndexCagra` object can be cloned to initialize the base layer of a CPU HNSW index. This is done via the `IndexHNSWCagra` class. Thus creating an HNSW index and adding vectors to it can be accelerated on the GPU using faster CAGRA index build times. `IndexHNSWCagra` has a parameter called `base_level_only`. If `base_level_only=True`, only the base layer of the HNSW index is constructed while cloning a CAGRA graph. This currently does not allow a user to add new vectors to the HNSW index. If `base_level_only=False`, the CAGRA index is still used to initialize the base layer of the HNSW index, but new vectors can be added to the index using the HNSW `add` API. 
```
faiss::gpu::GpuIndexCagra gpu_cagra_index(res, d);
// For the CAGRA index, the train stage is used for building a graph with all the vectors. There
// is no separate add stage.
gpu_cagra_index.train(n, xb);
faiss::IndexHNSWCagra* cpu_hnsw_index;
// Additional vectors can be added to the index if `base_level_only` is set to `false` for the
// HNSW index.
cpu_hnsw_index->base_level_only = false;
// Initialize the base layer of the HNSW index with the CAGRA graph.
gpu_cagra_index.copyTo(cpu_hnsw_index);
// By now, the HNSW index has all the vectors from the original CAGRA index. But it also has the
// ability to add new vectors as if they were added to a regular CPU HNSW index.
cpu_hnsw_index->add(n, newVecs);
```

## Performance

### IVF Indexes

### CAGRA + HNSW