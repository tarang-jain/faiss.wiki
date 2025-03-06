## cuVS Overview 

[cuVS](https://github.com/rapidsai/cuvs) contains state-of-the-art implementations of several algorithms for running approximate nearest neighbors and clustering on the GPU. The primary goal of cuVS is to simplify the use of GPUs for vector similarity search and clustering. cuVS is built on top of the [RAPIDS RAFT](https://github.com/rapidsai/raft) library of high performance machine learning primitives.

## RMM

cuVS internally uses [Rapids Memory Manager (RMM)](https://github.com/facebookresearch/faiss/blob/master/faiss/gpu/GpuClonerOptions.h) to allow customizing device and host memory allocation patterns. With cuVS enabled, FAISS' GPU resource manager is also configured to use RMM. The following example shows how to construct a best fit pool allocator with an initial size of 1 GiB. The pool uses `rmm::mr::cuda_memory_resource` as its “upstream” resource for pure device allocations.

In C++:
```
#include <rmm/mr/device/device_memory_resource.hpp>
#include<rmm/mr/per_device_resource.hpp>
// Set pool memory resource for the current device with 1 GiB initial pool size. All allocations use the same pool.
rmm::mr::pool_memory_resource<rmm::mr::device_memory_resource> pool_mr(
rmm::mr::get_current_device_resource(), 1024 * 1024 * 1024ull);
rmm::mr::set_current_device_resource(&pool_mr);
```

In Python:
```
import rmm
pool = rmm.mr.PoolMemoryResource(rmm.mr.CudaMemoryResource(),
                                 initial_pool_size=2 ** 30)
# Set the RMM resource for the current device
rmm.mr.set_per_device_resource(pool)
# Or set the RMM resource for a particular device
rmm.mr.set_per_device_resource(0, pool)
```

In a cuVS enabled build, the StandardGpuResources object uses the current RMM device resource set by the user to do device allocations.

Note: RMM's Python interface is not a direct dependency of FAISS and must be installed externally:
```
conda install -c rapidsai rmm
```

## Implemented indexes

The GPU indexes - ```GpuIndexFlat```, ```GpuIndexIVFFlat``` and ```GpuIndexIVFPQ``` can use cuVS implementations. In addition, the graph-based [CAGRA](https://arxiv.org/pdf/2308.15136) index has been added to FAISS for faster search at high recall levels.

### CAGRA

[CAGRA](https://arxiv.org/pdf/2308.15136), or (C)UDA (A)NN (GRA)ph-based, is a new graph-based index supported in FAISS through cuVS. It is based loosely on the popular navigable small-world graph (NSG) algorithm, but which has been built from the ground-up specifically for the GPU. CAGRA constructs a flat graph representation by first building a kNN graph of the training points and then removing redundant paths between neighbors.

The CAGRA algorithm has two basic steps:
1. Construct a kNN graph
2. Prune redundant routes from the kNN graph.

cuVS provides IVF-PQ and NN-Descent strategies for building the initial kNN graph and these can be selected in index params object during index construction. A cuVS CAGRA index can be built through FAISS and serialized to a CPU HNSW index, thereby providing more flexibility while constructing HNSW indexes. More details on this are in the next chapter.

## Improvements over Regular FAISS GPU Indices

* Relaxed parameter settings for GpuIndexIVFPQ:
  * There are no fixed values of code sizes as long as the number of codes representing a vector is lesser than or equal to the base dimension of the dataset
  * GpuIndexIVFPQ indexes with 56 bytes per code or more do not require the use of the float16 IVFPQ mode and the shared memory limitations of regualar GPU indices do not apply
  * cuVS allows for the number of bits per code to be in the closed interval [4, 8], whereas regular FAISS GPU indexes only support 8 bits per PQ code
* The use of RMM allows for automatic temporary memory allocations with pooled memory resources and gives users more control over how memory is allocated
* Performance: cuVS indexes are highly optimized and index builds are significantly faster than FAISS GPU index Train + Add. The performance is compared in the next chapter.

## Limitations

* Searching multi-GPU indexes is not supported for cuVS indexes through FAISS. In general, building and searching multi-GPU cuVS indexes can be done by installing cuVS directly
* precomputed tables are not supported for GpuIndexIVFPQ built with cuVS
* calling reserveVecs on a GpuIndexIVFPQ or GpuIndexIVFFlat is not supported
* searchPreassigned to find nearest neighbors for IVF indices with pre-assigned centroids is not supported
* `INDICES_64_BIT` is the only indices storage option available for cuVS indexes
* Building from source: Building Faiss from source with cuVS enabled is slower