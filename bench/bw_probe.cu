// Bandwidth probe: how fast can we move the buffers that the projector needs?
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

static double benchMs(void (*fn)(void *), void *arg, int iters)
{
	cudaEvent_t a, b;
	cudaEventCreate(&a);
	cudaEventCreate(&b);
	// warmup
	fn(arg);
	cudaDeviceSynchronize();
	std::vector<double> ts;
	for (int i = 0; i < iters; ++i)
	{
		cudaEventRecord(a);
		fn(arg);
		cudaEventRecord(b);
		cudaEventSynchronize(b);
		float ms = 0;
		cudaEventElapsedTime(&ms, a, b);
		ts.push_back(ms);
	}
	std::sort(ts.begin(), ts.end());
	cudaEventDestroy(a);
	cudaEventDestroy(b);
	return ts[ts.size() / 2];
}

struct Buf
{
	float *dev = nullptr;
	void *pageable = nullptr;
	void *pinned = nullptr;
	size_t bytes = 0;
};

static void h2dPageable(void *p)
{
	Buf *b = (Buf *)p;
	cudaMemcpy(b->dev, b->pageable, b->bytes, cudaMemcpyHostToDevice);
}
static void h2dPinned(void *p)
{
	Buf *b = (Buf *)p;
	cudaMemcpy(b->dev, b->pinned, b->bytes, cudaMemcpyHostToDevice);
}
static void h2dPinnedAsync(void *p)
{
	Buf *b = (Buf *)p;
	cudaMemcpyAsync(b->dev, b->pinned, b->bytes, cudaMemcpyHostToDevice);
	cudaDeviceSynchronize();
}
static void d2hPageable(void *p)
{
	Buf *b = (Buf *)p;
	cudaMemcpy(b->pageable, b->dev, b->bytes, cudaMemcpyDeviceToHost);
}
static void d2hPinned(void *p)
{
	Buf *b = (Buf *)p;
	cudaMemcpy(b->pinned, b->dev, b->bytes, cudaMemcpyDeviceToHost);
}
static void d2hPinnedAsync(void *p)
{
	Buf *b = (Buf *)p;
	cudaMemcpyAsync(b->pinned, b->dev, b->bytes, cudaMemcpyDeviceToHost);
	cudaDeviceSynchronize();
}
static void memsetDev(void *p)
{
	Buf *b = (Buf *)p;
	cudaMemset(b->dev, 0xFF, b->bytes);
}
static void memsetAsyncDev(void *p)
{
	Buf *b = (Buf *)p;
	cudaMemsetAsync(b->dev, 0xFF, b->bytes);
	cudaDeviceSynchronize();
}
static void d2dCopy(void *p)
{
	Buf *b = (Buf *)p;
	cudaMemcpy(b->dev, b->dev, b->bytes, cudaMemcpyDeviceToDevice);
}

int main()
{
	const size_t MB = 1024 * 1024;
	printf("%-24s %10s %10s\n", "op", "ms", "GB/s");
	for (size_t bytes : {(size_t)(16 * MB), (size_t)(66 * MB), (size_t)(100 * MB)})
	{
		Buf b;
		b.bytes = bytes;
		cudaMalloc((void **)&b.dev, bytes);
		b.pageable = malloc(bytes);
		memset(b.pageable, 1, bytes);
		cudaHostAlloc(&b.pinned, bytes, cudaHostAllocDefault);
		memset(b.pinned, 1, bytes);
		struct
		{
			const char *name;
			void (*fn)(void *);
		} ops[] = {
			{"H2D pageable", h2dPageable},
			{"H2D pinned", h2dPinned},
			{"H2D pinned async", h2dPinnedAsync},
			{"D2H pageable", d2hPageable},
			{"D2H pinned", d2hPinned},
			{"D2H pinned async", d2hPinnedAsync},
			{"device memset", memsetDev},
			{"device memset async", memsetAsyncDev},
			{"D2D copy", d2dCopy},
		};
		printf("--- %.1f MB\n", bytes / (double)MB);
		for (auto &op : ops)
		{
			double ms = benchMs(op.fn, &b, 15);
			printf("%-24s %10.3f %10.2f\n", op.name, ms, bytes / (ms * 1e6));
		}
		cudaFree(b.dev);
		free(b.pageable);
		cudaFreeHost(b.pinned);
	}
	return 0;
}

