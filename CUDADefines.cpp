#include "CUDADefines.h"

#include <cmath>


namespace CUDA_LYJ
{
	namespace
	{
		void uploadSIFTDescriptors(float* deviceDescriptors, int descriptorCount, const float* descriptors,
			bool normalizeDescriptors)
		{
			if (descriptorCount <= 0)
				return;
			if (!normalizeDescriptors)
			{
				cudaMemcpy(deviceDescriptors, descriptors,
					static_cast<size_t>(descriptorCount) * CUDASIFTDESCSIZE * sizeof(float), cudaMemcpyHostToDevice);
				return;
			}
			std::vector<float> normalized(static_cast<size_t>(descriptorCount) * CUDASIFTDESCSIZE);
			for (int descriptorIndex = 0; descriptorIndex < descriptorCount; ++descriptorIndex)
			{
				const float* source = descriptors + descriptorIndex * CUDASIFTDESCSIZE;
				float* destination = normalized.data() + descriptorIndex * CUDASIFTDESCSIZE;
				float squareNorm = 0.0f;
				for (int i = 0; i < CUDASIFTDESCSIZE; ++i)
					squareNorm += source[i] * source[i];
				const float scale = squareNorm > 0.0f ? 1.0f / std::sqrt(squareNorm) : 0.0f;
				for (int i = 0; i < CUDASIFTDESCSIZE; ++i)
					destination[i] = source[i] * scale;
			}
			cudaMemcpy(deviceDescriptors, normalized.data(), normalized.size() * sizeof(float), cudaMemcpyHostToDevice);
		}
	}

	ProjectorCache::ProjectorCache(unsigned int _PSize, unsigned int _fSize, int _w, int _h)
	:PSize_(_PSize), fSize_(_fSize), w_(_w), h_(_h)
	{
		init(PSize_, fSize_, w_, h_);
	}
	ProjectorCache::~ProjectorCache()
	{
		cudaFree(pixelsDev_);
		cudaFree(ctrPixelsDev_);
		cudaFree(depthDev_);
		cudaFree(dIdsDev_);
		cudaFree(fIdsDev_);
		cudaFree(fNormalZDev_);
		cudaFree(faceIdsDev_);
		cudaFree(pointIdsDev_);
		cudaFree(pointMaskDev_);
		cudaFree(isPVisibleDev_);
		cudaFree(isFVisibleDev_);
	}
	void ProjectorCache::init(unsigned int _PSize, unsigned int _fSize, int _w, int _h)
	{
		PSize_ = _PSize;
		fSize_ = _fSize;
		w_ = _w;
		h_ = _h;

		cudaMalloc((void**)&pixelsDev_, PSize_ * 3 * sizeof(float));
		cudaMalloc((void**)&ctrPixelsDev_, fSize_ * 3 * sizeof(float));
		cudaMalloc((void**)&depthDev_, w_ * h_ * sizeof(float));
		cudaMalloc((void**)&dIdsDev_, w_ * h_ * sizeof(unsigned long long));
		cudaMalloc((void**)&fIdsDev_, w_ * h_ * sizeof(unsigned int));
		cudaMalloc((void**)&fNormalZDev_, fSize_ * sizeof(float));
		cudaMalloc((void**)&faceIdsDev_, fSize_ * sizeof(unsigned int));
		cudaMalloc((void**)&pointIdsDev_, PSize_ * sizeof(unsigned int));
		cudaMalloc((void**)&pointMaskDev_, PSize_ * sizeof(char));
		cudaMalloc((void**)&isPVisibleDev_, PSize_ * sizeof(char));
		cudaMalloc((void**)&isFVisibleDev_, fSize_ * sizeof(char));
	}

	ORBMatcherCache::ORBMatcherCache()
	{
		init();
	}
	ORBMatcherCache::~ORBMatcherCache()
	{
		cudaFree(featureGrid2Dev_);
		cudaFree(eveFeatureGrid2SzDev_);
		cudaFree(kps1Dev_);
		cudaFree(kps2Dev_);
		cudaFree(descs1Dev_);
		cudaFree(descs2Dev_);
		cudaFree(Pcs1Dev_);
		cudaFree(Pcs2Dev_);
		cudaFree(Pws1Dev_);
		cudaFree(bPws1Dev_);

		cudaFree(match2to1Dev_);
		cudaFree(reverseMatchDev_);
	}
	void ORBMatcherCache::init()
	{
		wGrid_ = (CUDAORBMAXW + CUDAORBGRIDSOLU - 1) / CUDAORBGRIDSOLU;
		hGrid_ = (CUDAORBMAXH + CUDAORBGRIDSOLU - 1) / CUDAORBGRIDSOLU;

		cudaMalloc((void**)&featureGrid2Dev_, wGrid_ * hGrid_ * CUDAORBEVECELLSIZE * sizeof(short));
		cudaMalloc((void**)&eveFeatureGrid2SzDev_, wGrid_ * hGrid_ * sizeof(char));
		cudaMalloc((void**)&kps1Dev_, CUDAORBKPSIZE * 2 * sizeof(float));
		cudaMalloc((void**)&kps2Dev_, CUDAORBKPSIZE * 2 * sizeof(float));
		cudaMalloc((void**)&descs1Dev_, CUDAORBKPSIZE * 8 * sizeof(unsigned int));
		cudaMalloc((void**)&descs2Dev_, CUDAORBKPSIZE * 8 * sizeof(unsigned int));
		cudaMalloc((void**)&Pcs1Dev_, CUDAORBKPSIZE * sizeof(float3));
		cudaMalloc((void**)&Pcs2Dev_, CUDAORBKPSIZE * sizeof(float3));
		cudaMalloc((void**)&Pws1Dev_, CUDAORBKPSIZE * sizeof(float3));
		cudaMalloc((void**)&bPws1Dev_, CUDAORBKPSIZE * sizeof(char));

		cudaMalloc((void**)&match2to1Dev_, CUDAORBKPSIZE * sizeof(short));
		cudaMalloc((void**)&reverseMatchDev_, CUDAORBKPSIZE * sizeof(short));
	}
	void ORBMatcherCache::upload1(int _kpSz, float* _Tcw, float* _Twc, float* _kps, unsigned int* _descs, float* _Pcs, float* _Pws, char* _bPws)
	{
		hasDescs1_ = _descs != nullptr;
		kpSz1_ = hasDescs1_ ? (_kpSz < 0 ? 0 : (_kpSz > CUDAORBKPSIZE ? CUDAORBKPSIZE : _kpSz)) : 0;
		if (_Tcw != nullptr)
			Tcw1Dev_.upload(_Tcw);
		if (_Twc != nullptr)
			Twc1Dev_.upload(_Twc);
		if (_kps != nullptr)
			cudaMemcpy(kps1Dev_, _kps, kpSz1_ * 2 * sizeof(float), cudaMemcpyHostToDevice);
		if (hasDescs1_)
			cudaMemcpy(descs1Dev_, _descs, kpSz1_ * 8 * sizeof(unsigned int), cudaMemcpyHostToDevice);
		hasPcs1_ = _Pcs != nullptr;
		hasPws1_ = _Pws != nullptr && _bPws != nullptr;
		if (_Pcs != nullptr)
			cudaMemcpy(Pcs1Dev_, _Pcs, kpSz1_ * sizeof(float3), cudaMemcpyHostToDevice);
		if (_Pws != nullptr)
			cudaMemcpy(Pws1Dev_, _Pws, kpSz1_ * sizeof(float3), cudaMemcpyHostToDevice);
		if (_bPws != nullptr)
			cudaMemcpy(bPws1Dev_, _bPws, kpSz1_ * sizeof(char), cudaMemcpyHostToDevice);
	}
	void ORBMatcherCache::upload2(int _kpSz, float* _Tcw, float* _Twc, short* _featureGrid, char* eveFeatureGrid, float* _kps, unsigned int* _descs, float* _Pcs)
	{
		hasDescs2_ = _descs != nullptr;
		kpSz2_ = hasDescs2_ ? (_kpSz < 0 ? 0 : (_kpSz > CUDAORBKPSIZE ? CUDAORBKPSIZE : _kpSz)) : 0;
		if (_Tcw != nullptr)
			Tcw2Dev_.upload(_Tcw);
		if (_Twc != nullptr)
			Twc2Dev_.upload(_Twc);
		if (_featureGrid != nullptr)
			cudaMemcpy(featureGrid2Dev_, _featureGrid, wGrid_ * hGrid_ * CUDAORBEVECELLSIZE * sizeof(short), cudaMemcpyHostToDevice);
		if (eveFeatureGrid != nullptr)
			cudaMemcpy(eveFeatureGrid2SzDev_, eveFeatureGrid, wGrid_ * hGrid_ * sizeof(char), cudaMemcpyHostToDevice);
		if (_kps != nullptr)
			cudaMemcpy(kps2Dev_, _kps, kpSz2_ * 2 * sizeof(float), cudaMemcpyHostToDevice);
		if (hasDescs2_)
			cudaMemcpy(descs2Dev_, _descs, kpSz2_ * 8 * sizeof(unsigned int), cudaMemcpyHostToDevice);
		hasPcs2_ = _Pcs != nullptr;
		if (_Pcs != nullptr)
			cudaMemcpy(Pcs2Dev_, _Pcs, kpSz2_ * sizeof(float3), cudaMemcpyHostToDevice);
	}
	void ORBMatcherCache::upload1(int _kpSz, const unsigned int* _descs)
	{
		hasDescs1_ = _descs != nullptr;
		hasPcs1_ = false;
		hasPws1_ = false;
		kpSz1_ = hasDescs1_ ? (_kpSz < 0 ? 0 : (_kpSz > CUDAORBKPSIZE ? CUDAORBKPSIZE : _kpSz)) : 0;
		if (hasDescs1_)
			cudaMemcpy(descs1Dev_, _descs, kpSz1_ * 8 * sizeof(unsigned int), cudaMemcpyHostToDevice);
	}
	void ORBMatcherCache::upload2(int _kpSz, const unsigned int* _descs)
	{
		hasDescs2_ = _descs != nullptr;
		hasPcs2_ = false;
		kpSz2_ = hasDescs2_ ? (_kpSz < 0 ? 0 : (_kpSz > CUDAORBKPSIZE ? CUDAORBKPSIZE : _kpSz)) : 0;
		if (hasDescs2_)
			cudaMemcpy(descs2Dev_, _descs, kpSz2_ * 8 * sizeof(unsigned int), cudaMemcpyHostToDevice);
	}

	SIFTMatcherCache::SIFTMatcherCache()
	{
		init();
	}

	SIFTMatcherCache::~SIFTMatcherCache()
	{
		cudaFree(descs1Dev_);
		cudaFree(descs2Dev_);
		cudaFree(Pcs1Dev_);
		cudaFree(Pcs2Dev_);
		cudaFree(match2to1Dev_);
		cudaFree(reverseMatchDev_);
	}

	void SIFTMatcherCache::init()
	{
		cudaMalloc((void**)&descs1Dev_, CUDASIFTKPSIZE * CUDASIFTDESCSIZE * sizeof(float));
		cudaMalloc((void**)&descs2Dev_, CUDASIFTKPSIZE * CUDASIFTDESCSIZE * sizeof(float));
		cudaMalloc((void**)&Pcs1Dev_, CUDASIFTKPSIZE * sizeof(float3));
		cudaMalloc((void**)&Pcs2Dev_, CUDASIFTKPSIZE * sizeof(float3));
		cudaMalloc((void**)&match2to1Dev_, CUDASIFTKPSIZE * sizeof(short));
		cudaMalloc((void**)&reverseMatchDev_, CUDASIFTKPSIZE * sizeof(short));
	}

	void SIFTMatcherCache::upload1(int _kpSz, float* _Twc, const float* _descs, const float* _Pcs,
		bool _normalizeDescriptors)
	{
		hasDescs1_ = _descs != nullptr;
		hasPcs1_ = _Pcs != nullptr;
		kpSz1_ = hasDescs1_ ? (_kpSz < 0 ? 0 : (_kpSz > CUDASIFTKPSIZE ? CUDASIFTKPSIZE : _kpSz)) : 0;
		if (_Twc != nullptr)
			Twc1Dev_.upload(_Twc);
		if (hasDescs1_)
			uploadSIFTDescriptors(descs1Dev_, kpSz1_, _descs, _normalizeDescriptors);
		if (hasPcs1_)
			cudaMemcpy(Pcs1Dev_, _Pcs, kpSz1_ * sizeof(float3), cudaMemcpyHostToDevice);
	}

	void SIFTMatcherCache::upload2(int _kpSz, float* _Twc, const float* _descs, const float* _Pcs,
		bool _normalizeDescriptors)
	{
		hasDescs2_ = _descs != nullptr;
		hasPcs2_ = _Pcs != nullptr;
		kpSz2_ = hasDescs2_ ? (_kpSz < 0 ? 0 : (_kpSz > CUDASIFTKPSIZE ? CUDASIFTKPSIZE : _kpSz)) : 0;
		if (_Twc != nullptr)
			Twc2Dev_.upload(_Twc);
		if (hasDescs2_)
			uploadSIFTDescriptors(descs2Dev_, kpSz2_, _descs, _normalizeDescriptors);
		if (hasPcs2_)
			cudaMemcpy(Pcs2Dev_, _Pcs, kpSz2_ * sizeof(float3), cudaMemcpyHostToDevice);
	}

	void SIFTMatcherCache::upload1(int _kpSz, const float* _descs, bool _normalizeDescriptors)
	{
		upload1(_kpSz, nullptr, _descs, nullptr, _normalizeDescriptors);
	}

	void SIFTMatcherCache::upload2(int _kpSz, const float* _descs, bool _normalizeDescriptors)
	{
		upload2(_kpSz, nullptr, _descs, nullptr, _normalizeDescriptors);
	}

}
