// Benchmark of the public projector API (create + ProjectorCache + project).
// Build with bench\build.bat bench, run with --iters N.
#include "CUDAProjector.h"
#include "CUDADefines.h"
#include "CUDACommon.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace CUDA_LYJ;

namespace
{

	struct Scene
	{
		std::vector<float> P, C, N;
		std::vector<unsigned int> F;
		unsigned int vn = 0, fn = 0;
	};

	template <typename Fn>
	void addGrid(Scene &s, int nu, int nv, const Fn &f)
	{
		const unsigned int base = s.vn;
		for (int j = 0; j <= nv; ++j)
			for (int i = 0; i <= nu; ++i)
			{
				float x, y, z;
				f((float)i / nu, (float)j / nv, x, y, z);
				s.P.push_back(x);
				s.P.push_back(y);
				s.P.push_back(z);
			}
		const unsigned int stride = nu + 1;
		for (int j = 0; j < nv; ++j)
			for (int i = 0; i < nu; ++i)
			{
				unsigned int v0 = base + j * stride + i, v1 = v0 + 1, v2 = v0 + stride, v3 = v2 + 1;
				s.F.push_back(v0);
				s.F.push_back(v1);
				s.F.push_back(v3);
				s.F.push_back(v0);
				s.F.push_back(v3);
				s.F.push_back(v2);
			}
		s.vn = base + (unsigned int)((nu + 1) * (nv + 1));
	}

	void finalize(Scene &s)
	{
		s.fn = (unsigned int)(s.F.size() / 3);
		s.C.resize(3 * s.fn);
		s.N.resize(3 * s.fn);
		for (unsigned int fi = 0; fi < s.fn; ++fi)
		{
			const unsigned int i0 = s.F[3 * fi], i1 = s.F[3 * fi + 1], i2 = s.F[3 * fi + 2];
			float3 p0 = make_float3(s.P[3 * i0], s.P[3 * i0 + 1], s.P[3 * i0 + 2]);
			float3 p1 = make_float3(s.P[3 * i1], s.P[3 * i1 + 1], s.P[3 * i1 + 2]);
			float3 p2 = make_float3(s.P[3 * i2], s.P[3 * i2 + 1], s.P[3 * i2 + 2]);
			float3 c = make_float3((p0.x + p1.x + p2.x) / 3.f, (p0.y + p1.y + p2.y) / 3.f, (p0.z + p1.z + p2.z) / 3.f);
			s.C[3 * fi] = c.x;
			s.C[3 * fi + 1] = c.y;
			s.C[3 * fi + 2] = c.z;
			float3 e1 = make_float3(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z);
			float3 e2 = make_float3(p2.x - p0.x, p2.y - p0.y, p2.z - p0.z);
			float3 n = make_float3(e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x);
			const float len = sqrtf(n.x * n.x + n.y * n.y + n.z * n.z);
			if (len > 0)
			{
				n.x /= len;
				n.y /= len;
				n.z /= len;
			}
			if (n.x * c.x + n.y * c.y + n.z * c.z > 0)
			{
				n.x = -n.x;
				n.y = -n.y;
				n.z = -n.z;
			}
			s.N[3 * fi] = n.x;
			s.N[3 * fi + 1] = n.y;
			s.N[3 * fi + 2] = n.z;
		}
	}

	/// back wall + floor + ceiling: many small triangles
	Scene makeRoom(int nuWall, int nvWall, int nuSide, int nvSide)
	{
		Scene s;
		addGrid(s, nuWall, nvWall, [](float u, float v, float &x, float &y, float &z) {
			x = -3.0f + 6.0f * u;
			y = -1.8f + 3.6f * v;
			z = 4.0f;
		});
		addGrid(s, nuSide, nvSide, [](float u, float v, float &x, float &y, float &z) {
			x = -3.0f + 6.0f * u;
			y = -1.8f;
			z = 4.0f - 3.0f * v;
		});
		addGrid(s, nuSide, nvSide, [](float u, float v, float &x, float &y, float &z) {
			x = -3.0f + 6.0f * u;
			y = 1.8f;
			z = 4.0f - 3.0f * v;
		});
		finalize(s);
		return s;
	}

	/// sphere close to the camera: large triangles
	Scene makeSphere(int nu, int nv, float R, float cz)
	{
		Scene s;
		addGrid(s, nu, nv, [&](float u, float v, float &x, float &y, float &z) {
			const float phi = 3.14159265f * u;
			const float th = 3.14159265f * v;
			x = R * sinf(th) * cosf(phi);
			y = R * cosf(th);
			z = cz + R * sinf(th) * sinf(phi);
		});
		finalize(s);
		return s;
	}

	struct Params
	{
		int w = 1920, h = 1080;
		float cam[8] = {1100.f, 1100.f, 960.f, 540.f, 0.f, 0.f, 0.f, 0.f};
		unsigned int model = 0;
		float minD = 0.0f, maxD = FLT_MAX, csTh = 0.0f, detDTh = 1.0f;
	};

	double median(std::vector<double> v)
	{
		if (v.empty())
			return 0.0;
		std::sort(v.begin(), v.end());
		return v[v.size() / 2];
	}

	template <typename Body>
	double timeIt(Body body)
	{
		cudaEvent_t a, b;
		cudaEventCreate(&a);
		cudaEventCreate(&b);
		cudaEventRecord(a);
		body();
		cudaEventRecord(b);
		cudaEventSynchronize(b);
		float ms = 0;
		cudaEventElapsedTime(&ms, a, b);
		cudaEventDestroy(a);
		cudaEventDestroy(b);
		return (double)ms;
	}

}

int main(int argc, char **argv)
{
	setvbuf(stdout, nullptr, _IONBF, 0);
	int iters = 20;
	for (int i = 1; i < argc; ++i)
	{
		if (!strcmp(argv[i], "--iters") && i + 1 < argc)
			iters = atoi(argv[++i]);
	}

	struct CaseDef
	{
		const char *name;
		Scene scene;
		Params params;
	};
	std::vector<CaseDef> cases;
	cases.push_back({"room-1080p", makeRoom(700, 400, 700, 250), Params{}});
	{
		Params q;
		q.w = 3840;
		q.h = 2160;
		q.cam[0] = 2200.f;
		q.cam[1] = 2200.f;
		q.cam[2] = 1920.f;
		q.cam[3] = 1080.f;
		cases.push_back({"room-4k", makeRoom(700, 400, 700, 250), q});
	}
	cases.push_back({"sphere-1080p", makeSphere(120, 60, 1.2f, 2.4f), Params{}});
	{
		Params q;
		q.model = 1;
		q.cam[4] = 0.05f;
		q.cam[5] = -0.01f;
		cases.push_back({"sphere-fisheye", makeSphere(120, 60, 1.2f, 2.4f), q});
	}

	printf("%-16s %9s %9s %9s %9s\n", "case", "faces", "init", "project", "vis-only");
	for (auto &c : cases)
	{
		const float Tcw[12] = {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};

		// per-call init pattern of the callers that build a handle per pose
		std::vector<double> initMs;
		for (int rep = 0; rep < 3; ++rep)
		{
			ProjectorCU *pro = new ProjectorCU();
			ProjectorCache *cache = nullptr;
			initMs.push_back(timeIt([&]() {
				pro->create(c.scene.P.data(), c.scene.vn, c.scene.C.data(), c.scene.N.data(), c.scene.F.data(),
							c.scene.fn, const_cast<float *>(c.params.cam), c.params.w, c.params.h,
							c.params.model == 0 ? CameraModel::Pinhole : CameraModel::Fisheye);
				cache = new ProjectorCache(c.scene.vn, c.scene.fn, c.params.w, c.params.h);
			}));
			delete cache;
			pro->release();
			delete pro;
		}

		ProjectorCU *pro = new ProjectorCU();
		pro->create(c.scene.P.data(), c.scene.vn, c.scene.C.data(), c.scene.N.data(), c.scene.F.data(), c.scene.fn,
					const_cast<float *>(c.params.cam), c.params.w, c.params.h,
					c.params.model == 0 ? CameraModel::Pinhole : CameraModel::Fisheye);
		ProjectorCache cache(c.scene.vn, c.scene.fn, c.params.w, c.params.h);

		std::vector<float> depth((size_t)c.params.w * c.params.h, 0.f);
		std::vector<unsigned int> fids((size_t)c.params.w * c.params.h, 0u);
		std::vector<char> visP(c.scene.vn, 0), visF(c.scene.fn, 0);

		std::vector<double> projMs, visMs;
		for (int it = 0; it < iters; ++it)
		{
			projMs.push_back(timeIt([&]() {
				pro->project(cache, const_cast<float *>(Tcw), depth.data(), fids.data(), visP.data(), visF.data(),
							 c.params.minD, c.params.maxD, c.params.csTh, c.params.detDTh);
			}));
		}
		for (int it = 0; it < iters; ++it)
		{
			visMs.push_back(timeIt([&]() {
				pro->project(cache, const_cast<float *>(Tcw), nullptr, nullptr, visP.data(), visF.data(),
							 c.params.minD, c.params.maxD, c.params.csTh, c.params.detDTh);
			}));
		}

		printf("%-16s %9u %9.3f %9.3f %9.3f\n", c.name, c.scene.fn, median(initMs), median(projMs),
			   median(visMs));

		pro->release();
		delete pro;
	}
	return 0;
}
