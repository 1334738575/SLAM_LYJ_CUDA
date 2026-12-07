#include "CUDAProjector.h"
#include "CUDACommon.cuh"
#include <cstdio>

namespace CUDA_LYJ
{

	__device__ float crossProduct2(const float2 &p1, const float2 &p2)
	{
		return p1.x * p2.y - p1.y * p2.x;
	}
	__device__ char isP2dInTriangleCU(const float2 &AB, const float2 &BC, const float2 &CA,
									  const float2 &AP, const float2 &BP, const float2 &CP)
	{
		float v1 = crossProduct2(AB, AP);
		float v2 = crossProduct2(BC, BP);
		float v3 = crossProduct2(CA, CP);
		if (v1 >= 0 && v2 >= 0 && v3 >= 0)
			return (char)1;
		if (v1 <= 0 && v2 <= 0 && v3 <= 0)
			return (char)1;
		return (char)0;
	}
	__device__ void imageToPoint(float *_cam, unsigned int _cameraModel, const float &_u, const float &_v, float3 &_p3d)
	{
		unprojectCameraPixel(_cam, _cameraModel, _u, _v, _p3d);
	}

	__device__ float3 transform(float *_T, const float3 &_p)
	{
		float3 ret;
		ret.x = _T[0] * _p.x + _T[3] * _p.y + _T[6] * _p.z + _T[9];
		ret.y = _T[1] * _p.x + _T[4] * _p.y + _T[7] * _p.z + _T[10];
		ret.z = _T[2] * _p.x + _T[5] * _p.y + _T[8] * _p.z + _T[11];
		return ret;
	}
	__device__ void transform(float *_T, const float3 &_p, float3 &_ret)
	{
		_ret.x = _T[0] * _p.x + _T[3] * _p.y + _T[6] * _p.z + _T[9];
		_ret.y = _T[1] * _p.x + _T[4] * _p.y + _T[7] * _p.z + _T[10];
		_ret.z = _T[2] * _p.x + _T[5] * _p.y + _T[8] * _p.z + _T[11];
		return;
	}

	__device__ float3 transformNormal(float *_T, const float3 &_n)
	{
		float3 ret;
		ret.x = _T[0] * _n.x + _T[3] * _n.y + _T[6] * _n.z;
		ret.y = _T[1] * _n.x + _T[4] * _n.y + _T[7] * _n.z;
		ret.z = _T[2] * _n.x + _T[5] * _n.y + _T[8] * _n.z;
		return ret;
	}
	__device__ void transformNormal(float *_T, const float3 &_n, float3 &_ret)
	{
		_ret.x = _T[0] * _n.x + _T[3] * _n.y + _T[6] * _n.z;
		_ret.y = _T[1] * _n.x + _T[4] * _n.y + _T[7] * _n.z;
		_ret.z = _T[2] * _n.x + _T[5] * _n.y + _T[8] * _n.z;
		return;
	}
	__device__ float transformNormalZ(float *_T, const float3 &_n)
	{
		return _T[2] * _n.x + _T[5] * _n.y + _T[8] * _n.z;
	}

	__device__ void pointToImage(float *_cam, unsigned int _cameraModel, const float3 &_p3d, float3 &_p2d)
	{
		projectCameraPoint(_cam, _cameraModel, _p3d, _p2d.x, _p2d.y);
		_p2d.z = _p3d.z;
	}

	__device__ void transformAndProjectPoint(float *_T, float3 *_pws, float3 *_p2ds, unsigned int _ind,
		float *_cam, unsigned int _cameraModel)
	{
		float3 pc = transform(_T, _pws[_ind]);
		if (pc.z == 0)
		{
			_p2ds[_ind].z = 0;
			return;
		}
		pointToImage(_cam, _cameraModel, pc, _p2ds[_ind]);
	}


	__global__ void testTransformCU(float *_T, float3 *_ps, float3 *_rets, unsigned int _vn, unsigned int _step)
	{
		unsigned int idx = (threadIdx.x + blockDim.x * blockIdx.x) * _step;
		if (idx >= _vn)
			return;
		for (unsigned int vi = idx; vi < idx + _step; ++vi)
		{
			if (vi >= _vn)
				break;
			// _rets[vi] = _T * _ps[vi];
			transform(_T, _ps[vi], _rets[vi]);
		}
	}
	void ProjectorCU::testTransformCUDA(const Mat34CU &_T, float3 *_ps, float3 *_rets, unsigned int _vn)
	{
		dim3 block(1024, 1);
		dim3 grid(1024, 1);
		unsigned int step = (_vn + 1024 * 1024 - 1) / (1024 * 1024);
		testTransformCU<<<grid, block>>>(_T.dataDev_, _ps, _rets, _vn, step);
	}

	__global__ void testTransformAndCameraCU(float *_T, float3 *_pws, float3 *_p2ds, unsigned int _vn,
		float *_cam, unsigned int _cameraModel, unsigned int _step)
	{
		unsigned int idx = (threadIdx.x + blockDim.x * blockIdx.x) * _step;
		if (idx >= _vn)
			return;
		for (unsigned int vi = idx; vi < idx + _step; ++vi)
		{
			if (vi >= _vn)
				break;
			transformAndProjectPoint(_T, _pws, _p2ds, vi, _cam, _cameraModel);
		}
	}
	__global__ void testSelectedTransformAndCameraCU(float *_T, float3 *_pws, float3 *_p2ds, unsigned int _vn,
		float *_cam, unsigned int _cameraModel, unsigned int *_ids, unsigned int _projectVn, unsigned int _step)
	{
		unsigned int idx = (threadIdx.x + blockDim.x * blockIdx.x) * _step;
		if (idx >= _projectVn)
			return;
		for (unsigned int i = idx; i < idx + _step; ++i)
		{
			if (i >= _projectVn)
				break;
			unsigned int vi = _ids[i];
			if (vi >= _vn)
				continue;
			transformAndProjectPoint(_T, _pws, _p2ds, vi, _cam, _cameraModel);
		}
	}
	void ProjectorCU::testTransformAndCameraCUDA(const Mat34CU &_T, float3 *_pws, float3 *_p2ds, unsigned int _vn, const CameraCU &_cam, unsigned int *_ids, unsigned int _projectVn, bool _useIds)
	{
		dim3 block(1024, 1);
		dim3 grid(1024, 1);
		if (!_useIds)
		{
			_projectVn = _vn;
			_ids = nullptr;
		}
		unsigned int step = (_projectVn + 1024 * 1024 - 1) / (1024 * 1024);
		if (_useIds)
			testSelectedTransformAndCameraCU<<<grid, block>>>(_T.dataDev_, _pws, _p2ds, _vn, _cam.paramsDev_, _cam.cameraModel_, _ids, _projectVn, step);
		else
			testTransformAndCameraCU<<<grid, block>>>(_T.dataDev_, _pws, _p2ds, _vn, _cam.paramsDev_, _cam.cameraModel_, step);
	}

	__global__ void testCameraCU(float3 *_p3ds, float3 *_p2ds, unsigned int _vn, int _w, int _h,
		float *_cam, unsigned int _cameraModel, unsigned int _step)
	{
		unsigned int idx = (threadIdx.x + blockDim.x * blockIdx.x) * _step;
		if (idx >= _vn)
			return;
		for (unsigned int vi = idx; vi < idx + _step; ++vi)
		{
			if (vi >= _vn)
				break;
			if (_p3ds[vi].z == 0)
			{
				_p2ds[vi].z = 0;
				continue;
			}
			pointToImage(_cam, _cameraModel, _p3ds[vi], _p2ds[vi]);
			// _p2ds[vi].z = 0;
			// printf("%f %f %f\n", _p3ds[vi].x, _p3ds[vi].y, _p3ds[vi].z);
			// printf("%f %f %f %f\n", _cam.paramsDev_[0], _cam.paramsDev_[1], _cam.paramsDev_[2], _cam.paramsDev_[3]);
			// printf("%f %f %f %f\n", _cam.paramsInvDev_[0], _cam.paramsInvDev_[1], _cam.paramsInvDev_[2], _cam.paramsInvDev_[3]);
			// printf("%f %f %f\n", _p2ds[vi].x, _p2ds[vi].y, _p2ds[vi].z);
			// printf("\n");
		}
	}
	void ProjectorCU::testCameraCUDA(float3 *_p3ds, float3 *_p2ds, unsigned int _vn, int _w, int _h, const CameraCU &_cam)
	{
		dim3 block(1024, 1);
		dim3 grid(1024, 1);
		unsigned int step = (_vn + 1024 * 1024 - 1) / (1024 * 1024);
		testCameraCU<<<grid, block>>>(_p3ds, _p2ds, _vn, _w, _h, _cam.paramsDev_, _cam.cameraModel_, step);
	}

	// ---------------------------------------------------------------------
	// depth buffer: 64-bit "min" key, high word = ordered float depth bits,
	// low word = face id. For depth > 0 the IEEE bit pattern is monotonic, so a
	// single atomicMin keeps the closest surface (ties -> smaller face id)
	// instead of the previous compare-and-swap retry loop.
	// Empty slots are 0xFFFFFFFF_FFFFFFFF (cudaMemset 0xFF).
	// ---------------------------------------------------------------------
	__device__ __forceinline__ unsigned long long makeDepthKey(float _depth, unsigned int _fid)
	{
		return ((unsigned long long)__float_as_uint(_depth) << 32) | (unsigned long long)_fid;
	}
	__device__ bool checkDepth(const float &_minD, const float &_maxD, const float &_d)
	{
		if (_d > _minD && _d < _maxD)
			return true;
		return false;
	}

	/// camera parameters kept in registers: the per-pixel loop writes through a
	/// raw pointer, so reloading _cam[...] on every pixel cannot be hoisted
	/// unless the values live in registers.
	struct CamRegs
	{
		float fx, fy, cx, cy;
		float k1, k2, k3, k4;
		unsigned int model;
	};

	__device__ __forceinline__ void loadCam(const float *_cam, unsigned int _model, CamRegs &_c)
	{
		_c.fx = _cam[0];
		_c.fy = _cam[1];
		_c.cx = _cam[2];
		_c.cy = _cam[3];
		_c.model = _model;
		_c.k1 = _c.k2 = _c.k3 = _c.k4 = 0.f;
		if (_model != 0u)
		{
			_c.k1 = _cam[4];
			_c.k2 = _cam[5];
			_c.k3 = _cam[6];
			_c.k4 = _cam[7];
		}
	}

	/// same iteration as unprojectCameraPixel(), but on register-cached params
	__device__ __forceinline__ void unprojectRayRegs(const CamRegs &_c, float _u, float _v, float &_rx, float &_ry)
	{
		const float xd = (_u - _c.cx) / _c.fx;
		const float yd = (_v - _c.cy) / _c.fy;
		if (_c.model == 0u)
		{
			_rx = xd;
			_ry = yd;
			return;
		}
		const float r = sqrtf(xd * xd + yd * yd);
		_rx = xd;
		_ry = yd;
		if (r < 1e-12f)
			return;
		float th = fminf(r, 1.57079632679f);
		for (int i = 0; i < 8; ++i)
		{
			const float t2 = th * th;
			const float t4 = t2 * t2;
			const float t6 = t4 * t2;
			const float t8 = t4 * t4;
			const float value = th * (1.0f + _c.k1 * t2 + _c.k2 * t4 + _c.k3 * t6 + _c.k4 * t8) - r;
			const float derivative = 1.0f + 3.0f * _c.k1 * t2 + 5.0f * _c.k2 * t4 +
				7.0f * _c.k3 * t6 + 9.0f * _c.k4 * t8;
			if (fabsf(derivative) < 1e-8f)
				break;
			th = fminf(fmaxf(th - value / derivative, 0.0f), 1.57079632679f);
		}
		const float scale = tanf(th) / r;
		_rx = xd * scale;
		_ry = yd * scale;
	}

	__global__ void __launch_bounds__(256) testDepthAndFidCU(const float *__restrict__ _T,
		const float3 *__restrict__ _p2ds, const uint3 *__restrict__ _faces, const float3 *__restrict__ _fNormals,
		char *__restrict__ _isFVisible, float *__restrict__ _fNormalZ, unsigned int _fn, int _w, int _h,
		float _minD, float _maxD, unsigned long long *__restrict__ _dIds, const float *_cam,
		unsigned int _cameraModel, const unsigned int *__restrict__ _faceIds, unsigned int _projectFn,
		const char *__restrict__ _pointMask)
	{
		float T[12];
#pragma unroll
		for (int i = 0; i < 12; ++i)
			T[i] = _T[i];

		CamRegs cam;
		loadCam(_cam, _cameraModel, cam);
		const float ifx = 1.0f / cam.fx;
		const float ify = 1.0f / cam.fy;

		for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < _projectFn; i += gridDim.x * blockDim.x)
		{
			const unsigned int fi = (_faceIds != nullptr) ? _faceIds[i] : i;
			if (fi >= _fn)
				continue;
			const uint3 face = _faces[fi];
			if (_pointMask != nullptr && (_pointMask[face.x] == 0 || _pointMask[face.y] == 0 || _pointMask[face.z] == 0))
				continue;

			const float3 a = _p2ds[face.x];
			const float3 b = _p2ds[face.y];
			const float3 c = _p2ds[face.z];
			if (a.z <= 0 || b.z <= 0 || c.z <= 0)
				continue;
			if (!checkDepth(_minD, _maxD, a.z) && !checkDepth(_minD, _maxD, b.z) && !checkDepth(_minD, _maxD, c.z))
				continue;

			int minu = (int)fminf(a.x, fminf(b.x, c.x)) - 1;
			int maxu = (int)fmaxf(a.x, fmaxf(b.x, c.x)) + 1;
			int minv = (int)fminf(a.y, fminf(b.y, c.y)) - 1;
			int maxv = (int)fmaxf(a.y, fmaxf(b.y, c.y)) + 1;
			if (minu >= _w || maxu < 0 || minv >= _h || maxv < 0)
				continue;
			minu = max(minu, 0);
			minv = max(minv, 0);
			maxu = min(maxu, _w - 1);
			maxv = min(maxv, _h - 1);

			const float3 n = transformNormal(T, _fNormals[fi]);
			_fNormalZ[fi] = n.z; // reused by dIds2DepthAndFids, avoids a per-pixel transform
			_isFVisible[fi] = 1;

			// plane offset from vertex a, exactly as before:
			// p = unproject(a.xy) * a.z; d = dot(n, p)
			float rax, ray;
			unprojectRayRegs(cam, a.x, a.y, rax, ray);
			const float d = n.x * (rax * a.z) + n.y * (ray * a.z) + n.z * a.z;

			// edge functions: 3 adds per pixel instead of 6 cross products
			const float e0x = b.x - a.x, e0y = b.y - a.y;
			const float e1x = c.x - b.x, e1y = c.y - b.y;
			const float e2x = a.x - c.x, e2y = a.y - c.y;

			if (_cameraModel == 0u)
			{
				// n . ray(u,v) is affine in (u,v) for a pinhole camera
				const float den0 = n.x * ifx;
				const float den1 = n.y * ify;
				const float denC = n.z - n.x * cam.cx * ifx - n.y * cam.cy * ify;
				for (int v = minv; v <= maxv; ++v)
				{
					const float pv = (float)v - a.y;
					const float qv = (float)v - b.y;
					const float rv = (float)v - c.y;
					float E0 = e0x * pv - e0y * ((float)minu - a.x);
					float E1 = e1x * qv - e1y * ((float)minu - b.x);
					float E2 = e2x * rv - e2y * ((float)minu - c.x);
					float den = den0 * (float)minu + den1 * (float)v + denC;
					for (int u = minu; u <= maxu; ++u)
					{
						const bool inside = (E0 >= 0.f && E1 >= 0.f && E2 >= 0.f) ||
											(E0 <= 0.f && E1 <= 0.f && E2 <= 0.f);
						if (inside && den != 0.f)
						{
							const float depth = d / den;
							if (checkDepth(_minD, _maxD, depth) && depth > 0.f)
								atomicMin(_dIds + v * _w + u, makeDepthKey(depth, fi));
						}
						E0 -= e0y;
						E1 -= e1y;
						E2 -= e2y;
						den += den0;
					}
				}
			}
			else
			{
				for (int v = minv; v <= maxv; ++v)
				{
					const float pv = (float)v - a.y;
					const float qv = (float)v - b.y;
					const float rv = (float)v - c.y;
					float E0 = e0x * pv - e0y * ((float)minu - a.x);
					float E1 = e1x * qv - e1y * ((float)minu - b.x);
					float E2 = e2x * rv - e2y * ((float)minu - c.x);
					for (int u = minu; u <= maxu; ++u)
					{
						const bool inside = (E0 >= 0.f && E1 >= 0.f && E2 >= 0.f) ||
											(E0 <= 0.f && E1 <= 0.f && E2 <= 0.f);
						if (inside)
						{
							// fisheye: the ray depends non-linearly on the pixel
							float rx, ry;
							unprojectRayRegs(cam, (float)u, (float)v, rx, ry);
							const float den = n.x * rx + n.y * ry + n.z;
							if (den != 0.f)
							{
								const float depth = d / den;
								if (checkDepth(_minD, _maxD, depth) && depth > 0.f)
									atomicMin(_dIds + v * _w + u, makeDepthKey(depth, fi));
							}
						}
						E0 -= e0y;
						E1 -= e1y;
						E2 -= e2y;
					}
				}
			}
		}
	}

	/// depth / face-id output in one pass over the pixel grid; the camera-space
	/// normal z is read from the per-face cache instead of being re-transformed
	/// per pixel, and fIds is produced on the device (no host-side unpack).
	__global__ void dIds2DepthAndFids(const unsigned long long *__restrict__ _dIds,
		const float *__restrict__ _fNormalZ, float *__restrict__ _depths, unsigned int *__restrict__ _fIds,
		float _csTh, unsigned int _fn, int _n)
	{
		for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < _n; i += gridDim.x * blockDim.x)
		{
			const unsigned long long key = _dIds[i];
			unsigned int fid = (unsigned int)key;
			float depth = FLT_MAX;
			if (fid < _fn && _fNormalZ[fid] < _csTh)
				depth = __uint_as_float((unsigned int)(key >> 32));
			else
				fid = UINT_MAX;
			_depths[i] = depth;
			if (_fIds != nullptr)
				_fIds[i] = fid;
		}
	}

	__device__ char checkPoint2UVZ(float3 *_p2ds, unsigned int _ind, float *_depth, unsigned int _w, unsigned int _h, float _detDTh)
	{
		int u = (int)_p2ds[_ind].x;
		int v = (int)_p2ds[_ind].y;
		if (u >= _w || u < 0 || v >= _h || v < 0)
			return 0;
		float &z = _p2ds[_ind].z;
		if (z <= 0)
			return 0;
		float ddd = _depth[v * _w + u];
		if (ddd != FLT_MAX && z <= (ddd + _detDTh) && z >= (ddd - _detDTh))
			return 1;
		for (int i = v - 1; i <= v + 1; ++i)
		{
			if (i < 0 || i >= _h)
				continue;
			for (int j = u - 1; j <= u + 1; ++j)
			{
				if (j < 0 || j >= _w)
					continue;
				float &zPre = _depth[i * _w + j];
				if (zPre == FLT_MAX)
					continue;
				if (ddd > zPre)
					ddd = zPre;
			}
		}
		if (ddd == FLT_MAX)
			return 0;
		if (z > (ddd + _detDTh) || z < (ddd - _detDTh))
			return 0;
		return 1;
	}

	__global__ void testSelectedPoint2UVZ(float3 *_p2ds, uint3 *_faces, unsigned int *_faceIds, char *_isVisible, float *_depth, unsigned int _w, unsigned int _h, float _detDTh, unsigned int _fn, unsigned int _projectFn, unsigned int _step)
	{
		unsigned int idx = (threadIdx.x + blockDim.x * blockIdx.x) * _step;
		if (idx >= _projectFn)
			return;
		for (unsigned int i = idx; i < idx + _step; ++i)
		{
			if (i >= _projectFn)
				break;
			unsigned int fi = _faceIds == nullptr ? i : _faceIds[i];
			if (fi >= _fn)
				continue;
			uint3 &face = _faces[fi];
			if (_isVisible[face.x] == 0 && checkPoint2UVZ(_p2ds, face.x, _depth, _w, _h, _detDTh))
				_isVisible[face.x] = 1;
			if (_isVisible[face.y] == 0 && checkPoint2UVZ(_p2ds, face.y, _depth, _w, _h, _detDTh))
				_isVisible[face.y] = 1;
			if (_isVisible[face.z] == 0 && checkPoint2UVZ(_p2ds, face.z, _depth, _w, _h, _detDTh))
				_isVisible[face.z] = 1;
		}
	}

	__global__ void testSelectedPointIds2UVZ(float3 *_p2ds, unsigned int *_pointIds, char *_isVisible, float *_depth, unsigned int _w, unsigned int _h, float _detDTh, unsigned int _vn, unsigned int _projectVn, unsigned int _step)
	{
		unsigned int idx = (threadIdx.x + blockDim.x * blockIdx.x) * _step;
		if (idx >= _projectVn)
			return;
		for (unsigned int i = idx; i < idx + _step; ++i)
		{
			if (i >= _projectVn)
				break;
			unsigned int ind = _pointIds[i];
			if (ind >= _vn)
				continue;
			if (_isVisible[ind] == 0 && checkPoint2UVZ(_p2ds, ind, _depth, _w, _h, _detDTh))
				_isVisible[ind] = 1;
		}
	}

	__global__ void testPoint2UVZ(float3 *_p2ds, char *_isVisible, float *_depth, unsigned int _w, unsigned int _h, float _detDTh, unsigned int _vn, unsigned int _step)
	{
		unsigned int idx = (threadIdx.x + blockDim.x * blockIdx.x) * _step;
		if (idx >= _vn)
			return;
		int u, v;
		float ddd;
		for (int ind = idx; ind < idx + _step; ++ind)
		{
			if (ind >= _vn)
				continue;
			u = (int)_p2ds[ind].x;
			v = (int)_p2ds[ind].y;
			if (u >= _w || u < 0 || v >= _h || v < 0)
				continue;
			float &z = _p2ds[ind].z;
			if (z <= 0)
				continue;
			ddd = _depth[v * _w + u];
			if (ddd != FLT_MAX && z <= (ddd + _detDTh) && z >= (ddd - _detDTh))
			{
				_isVisible[ind] = 1;
				continue;
			}
			for (int i = v - 1; i <= v + 1; ++i)
			{
				if (i < 0 || i >= _h)
					continue;
				for (int j = u - 1; j <= u + 1; ++j)
				{
					if (j < 0 || j >= _w)
						continue;
					float &zPre = _depth[i * _w + j];
					if (zPre == FLT_MAX)
						continue;
					if (ddd > zPre)
						ddd = zPre;
				}
			}
			if (ddd == FLT_MAX)
				continue;
			if (z > (ddd + _detDTh) || z < (ddd - _detDTh))
				continue;
			_isVisible[ind] = 1;
		}

		// for (int ind = idx; ind < idx + _step; ++ind)
		// {
		// 	if (ind >= _vn)
		// 		return;
		// 	u = (int)_p2ds[ind].x;
		// 	v = (int)_p2ds[ind].y;
		// 	if (u >= _w || u < 0 || v >= _h || v < 0)
		// 		continue;
		// 	float &z = _p2ds[ind].z;
		// 	if (z <= 0)
		// 		continue;
		// 	float &zPre = _depth[v * _w + u];
		// 	if (zPre == FLT_MAX) // TODO
		// 		continue;
		// 	if (z > (zPre + _detDTh))
		// 		continue;
		// 	_isVisible[ind] = 1;
		// }
	}

	__global__ void testCenter2UVZ(char *_isPVisible, float3 *_ctr2ds, uint3 *_faces, char *_isVisible, float *_depth, unsigned int _w, unsigned int _h, unsigned int _fn, unsigned int *_faceIds, unsigned int _projectFn, char *_pointMask, unsigned int _step)
	{
		unsigned int idx = (threadIdx.x + blockDim.x * blockIdx.x) * _step;
		if (idx >= _projectFn)
			return;
		//int u, v;
		for (int i = idx; i < idx + _step; ++i)
		{
			if (i >= _projectFn)
				return;
			unsigned int ind = _faceIds == nullptr ? i : _faceIds[i];
			if (ind >= _fn)
				continue;
			uint3 &face = _faces[ind];
			if (_pointMask != nullptr && (_pointMask[face.x] == 0 || _pointMask[face.y] == 0 || _pointMask[face.z] == 0))
				continue;
			if (_isVisible[ind] == 0 && _isPVisible[face.x] == 0 && _isPVisible[face.y] == 0 && _isPVisible[face.z] == 0)
				continue;
			// u = (int)_ctr2ds[ind].x;
			// v = (int)_ctr2ds[ind].y;
			// if (u >= _w || u < 0 || v >= _h || v < 0)
			// 	continue;
			// float &z = _ctr2ds[ind].z;
			// if (z <= 0)
			// 	continue;
			// float &zPre = _depth[v * _w + u];
			// if (zPre == FLT_MAX)
			// 	continue;
			// if (z > (zPre + 1))
			// 	continue;
			if (_isPVisible[face.x] == 1 || _isPVisible[face.y] == 1 || _isPVisible[face.z] == 1)
				_isVisible[ind] = 1;
			else
				_isVisible[ind] = 0;
		}
	}

	static inline unsigned int blockCount(unsigned int _n)
	{
		const unsigned int blockSize = 256;
		unsigned int blocks = (_n + blockSize - 1) / blockSize;
		if (blocks < 1)
			blocks = 1;
		if (blocks > 8192)
			blocks = 8192; // grid-stride handles the rest
		return blocks;
	}

	void ProjectorCU::testDepthAndFidAndCheckCUDA(const Mat34CU &_T, float3 *_p2ds, uint3 *_faces, float3 *_fNormals,
												  unsigned int _vn, unsigned int _fn, int _w, int _h, float3 *_ctr2ds, float _minD, float _maxD, float _csTh, float _detDTh,
												  float *_depths, unsigned long long *_dIds, char *_isPVisible, char *_isFVisible,
												  const CameraCU &_cam, unsigned int *_faceIds, unsigned int _projectFn, bool _useFaceIds,
												  unsigned int *_pointIds, unsigned int _projectVn, bool _usePointIds, char *_pointMask,
												  float *_fNormalZ, unsigned int *_fIds)
	{
		int threadNum = 1024;
		dim3 block(threadNum, 1);
		dim3 grid(threadNum, 1);
		if (!_useFaceIds)
		{
			_faceIds = nullptr;
			_projectFn = _fn;
		}
		if (!_usePointIds)
		{
			_pointIds = nullptr;
			_projectVn = _vn;
			_pointMask = nullptr;
		}
		unsigned int stepF = (_projectFn + threadNum * threadNum - 1) / (threadNum * threadNum);
		cudaMemset(_isFVisible, 0, _fn * sizeof(char));
		if (_projectFn > 0)
			testDepthAndFidCU<<<blockCount(_projectFn), 256>>>(
				_T.dataDev_, _p2ds, _faces, _fNormals, _isFVisible, _fNormalZ, _fn, _w, _h, _minD, _maxD, _dIds,
				_cam.paramsDev_, _cam.cameraModel_, _faceIds, _projectFn, _pointMask);

		dIds2DepthAndFids<<<blockCount((unsigned int)(_w * _h)), 256>>>(
			_dIds, _fNormalZ, _depths, _fIds, _csTh, _fn, _w * _h);

		unsigned int stepV = (_vn + threadNum * threadNum - 1) / (threadNum * threadNum);
		unsigned int stepSelectedV = (_projectVn + threadNum * threadNum - 1) / (threadNum * threadNum);
		cudaMemset(_isPVisible, 0, _vn * sizeof(char));
		if (_usePointIds)
			testSelectedPointIds2UVZ<<<grid, block>>>(_p2ds, _pointIds, _isPVisible, _depths, _w, _h, _detDTh, _vn, _projectVn, stepSelectedV);
		else if (_useFaceIds)
			testSelectedPoint2UVZ<<<grid, block>>>(_p2ds, _faces, _faceIds, _isPVisible, _depths, _w, _h, _detDTh, _fn, _projectFn, stepF);
		else
			testPoint2UVZ<<<grid, block>>>(_p2ds, _isPVisible, _depths, _w, _h, _detDTh, _vn, stepV);

		testCenter2UVZ<<<grid, block>>>(_isPVisible, _ctr2ds, _faces, _isFVisible, _depths, _w, _h, _fn, _faceIds, _projectFn, _pointMask, stepF);
	}
}
