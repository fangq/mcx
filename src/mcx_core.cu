/***************************************************************************//**
**  \mainpage Monte Carlo eXtreme - GPU accelerated Monte Carlo Photon Migration
**
**  \author Qianqian Fang <q.fang at neu.edu>
**  \copyright Qianqian Fang, 2009-2026
**
**  \section sref Reference
**  \li \c (\b Fang2009) Qianqian Fang and David A. Boas,
**          <a href="http://www.opticsinfobase.org/abstract.cfm?uri=oe-17-22-20178">
**          "Monte Carlo Simulation of Photon Migration in 3D Turbid Media Accelerated
**          by Graphics Processing Units,"</a> Optics Express, 17(22) 20178-20190 (2009).
**  \li \c (\b Yu2018) Leiming Yu, Fanny Nina-Paravecino, David Kaeli, and Qianqian Fang,
**          "Scalable and massively parallel Monte Carlo photon transport
**           simulations for heterogeneous computing platforms," J. Biomed. Optics,
**           23(1), 010504, 2018. https://doi.org/10.1117/1.JBO.23.1.010504
**  \li \c (\b Yan2020) Shijie Yan and Qianqian Fang* (2020), "Hybrid mesh and voxel
**          based Monte Carlo algorithm for accurate and efficient photon transport
**          modeling in complex bio-tissues," Biomed. Opt. Express, 11(11)
**          pp. 6262-6270. https://doi.org/10.1364/BOE.409468
**
**  \section sformat Formatting
**          Please always run "make pretty" inside the \c src folder before each commit.
**          The above command requires \c astyle to perform automatic formatting.
**
**  \section slicense License
**          GPL v3, see LICENSE.txt for details
*******************************************************************************/

/***************************************************************************//**
\file    mcx_core.cu

@brief   GPU kernel for MC simulations and CUDA host code

This unit contains both the GPU kernels (running on the GPU device) and host code
(running on the host) that initializes GPU buffers, calling kernels, retrieving
all computed results (fluence, diffuse reflectance, detected photon data) from GPU,
and post processing, such as normalization, saving data to file etc. The main
function of the GPU kernel is \c mcx_main_loop and the main function of the
host code is \c mcx_run_simulation.

This unit is written with CUDA-C and shall be compiled using nvcc in cuda-toolkit.

*******************************************************************************/

#define _USE_MATH_DEFINES
#include <cmath>

#include "mcx_core.h"
#include "mcx_tictoc.h"
#include "mcx_const.h"

#include "cuda_to_hip.h"

#if !defined(USE_HIP) && !defined(__HIP_PLATFORM_AMD__)
    #include <cuda.h>
#endif

#ifndef MCX_HD
    #define MCX_HD __host__ __device__  /**< pure ray-tracing helpers, also callable from host unit tests (test/unit) */
#endif

#ifdef USE_DOUBLE
    typedef double OutputType;
    #define SHADOWCOUNT 1
    #define ZERO        0.0
#else
    typedef float OutputType;
    #define SHADOWCOUNT 2
    #define ZERO        0.f
#endif


#if defined(USE_XOROSHIRO128P_RAND)
    #include "mcx_rand_xoroshiro128p.cu" //< Use USE_XOROSHIRO128P_RAND macro to enable xoroshiro128p+ RNG (XORSHIFT128P)
#elif defined(USE_POSIX_RAND)
    #include "mcx_rand_posix.cu"        //< Use USE_POSIX_RAND to enable POSIX erand48 RNG (POSIX)
#else                               //< The default RNG method is use xorshift128+ RNG (XORSHIFT128P)
    #include "mcx_rand_xorshift128p.cu"
#endif

#ifdef _OPENMP                      //< If compiled with -fopenmp with GCC, this enables OpenMP multi-threading for running simulation on multiple GPUs
    #include <omp.h>
#endif

#define CUDA_ASSERT(a)      mcx_cu_assess((a),__FILE__,__LINE__) //< macro to report CUDA errors

#define int2(a,b) make_int2(a,b)                   /**< int2 constructor */
#define int3(a,b,c) make_int3(a,b,c)               /**< int3 constructor */
#define uint2(a,b) make_uint2(a,b)                 /**< uint2 constructor */
#define uint3(a,b,c) make_uint3(a,b,c)             /**< uint3 constructor */
#define uint4(a,b,c,d) make_uint4(a,b,c,d)         /**< uint4 constructor */
#define float1(a) make_float1(a)                   /**< float1 constructor */
#define float2(a,b) make_float2(a,b)               /**< float2 constructor */
#define float3(a,b,c) make_float3(a,b,c)           /**< float3 constructor */
#define float4(a,b,c,d) make_float4(a,b,c,d)       /**< float4 constructor */

#define FL3(f) make_float3(f,f,f)
#define CUDA_NAN_F    (__int_as_float(0x7fffffff)) /**< NaN constant in CUDA */

#if !defined(__CUDA_ARCH_LIST__)
    #if defined(__CUDA_ARCH__)
        #define __CUDA_ARCH_LIST__ __CUDA_ARCH__
    #else
        #define __CUDA_ARCH_LIST__ 350
    #endif
#endif

// HIP provides float3 operators via HIP_vector_type; CUDA does not
#if !defined(USE_HIP) && !defined(__HIP_PLATFORM_AMD__)

/**
 * @brief Adding two float3 vectors c=a+b
 */

__device__ float3 operator +(const float3& a, const float3& b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

/**
 * @brief Increatment a float3 vector by another float3, a+=b
 */

__device__ void operator +=(float3& a, const float3& b) {
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
}

/**
 * @brief Subtracting two float3 vectors c=a+b
 */

__device__ float3 operator -(const float3& a, const float3& b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}


/**
 * @brief Negating a float3 vector c=-a
 */

__device__ float3 operator -(const float3& a) {
    return make_float3(-a.x, -a.y, -a.z);
}

/**
 * @brief Front-multiplying a float3 with a scalar c=a*b
 */

__device__ float3 operator *(const float& a, const float3& b) {
    return make_float3(a * b.x, a * b.y, a * b.z);
}

/**
 * @brief Post-multiplying a float3 with a scalar c=a*b
 */

__device__ float3 operator *(const float3& a, const float& b) {
    return make_float3(a.x * b, a.y * b, a.z * b);
}

/**
 * @brief Multiplying two float3 vectors c=a*b
 */

__device__ float3 operator *(const float3& a, const float3& b) {
    return make_float3(a.x * b.x, a.y * b.y, a.z * b.z);
}

#endif // !USE_HIP

/**
 * @brief Dot-product of two float3 vectors c=a*b
 */

__device__ float dot(const float3& a, const float3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

/**
 * @brief Concatenated optical properties and det positions, stored in constant memory
 *
 * The first cfg.maxmedia elements of this array contain the optical properties of the
 * domains. Format: {x}:mua,{y}:mus,{z}:anisotropy (g),{w}:refractive index (n).
 * The following cfg.detnum elements of this array contains the detector information.
 * Format: {x,y,z}: the x/y/z coord. of the detector, and {w}: radius; all in grid unit.
 * The total length (both media properties and detector) is defined by
 * MAX_PROP_AND_DETECTORS, which is 4000 to fully utilize the constant memory space
 * (64kb=4096 float4)
 */

__constant__ float4 gproperty[MAX_PROP_AND_DETECTORS];


/**
 * @brief Simulation constant parameters stored in the constant memory
 *
 * This variable stores all constants used in the simulation.
 */

__constant__ MCXParam gcfg[1];

/**
 * @brief Per-block photon counter for the dynamic photon dispatch (gcfg->dynload)
 *
 * Photon lifetimes span orders of magnitude, so splitting the photons evenly over threads
 * up front makes every warp wait for its unluckiest lane. With gcfg->dynload set, the threads
 * of a block instead draw photons from this shared counter until it runs out. Replay indexes
 * the saved seeds/weights by thread id, and -A 0 and -A 2 are used for reproducible per-thread
 * photon streams, so these keep the static split.
 */
__shared__ int gblockphoton;

/**
 * @brief Photon id saved with each trajectory record (-D M/T)
 *
 * The static split gives thread tid the photons starting at tid*threadphoton+min(tid,oddphotons);
 * under dynamic dispatch the ids are interleaved over all threads instead - unique, not contiguous.
 */
#define MCX_TRAJ_ID(ndone, tid)  (gcfg->dynload ? ((uint)(ndone) * (blockDim.x * gridDim.x) + (uint)(tid)) \
                                  : ((uint)(ndone) + (uint)(tid) * gcfg->threadphoton + umin((uint)(tid), gcfg->oddphotons)))

/**
 * @brief Read one voxel label from the packed (1 byte/voxel) or the unpacked (uint) media buffer
 *
 * Plain label volumes with at most 127 tissue types are uploaded as one byte per voxel
 * (gcfg->bytemedia), which shrinks the random-access per-step label lookup 4x. Bit 7 carries
 * the DET_MASK detector flag. The index is clamped because skipvoid() can give up with the
 * index still outside the domain, which would run off the end of the smaller buffer.
 */
__device__ inline uint mcx_media_load(const uint media[], uint idx) {
    uint vox = (idx < gcfg->dimlen.z) ? idx : 0;

    if (gcfg->bytemedia) {
        uint v = (uint)(((const unsigned char*)media)[vox]);
        return (v & 0x7FU) | ((v & 0x80U) << 24);
    }

    return media[vox];
}

/**
 * @brief Read the upper half of the doubled media buffer (MEDIA_ASGN_F2H / MEDIA_2LABEL_SPLIT)
 *
 * Those formats are never packed, but the compiler may issue this load for a packed volume
 * too, where the doubled index runs past the 4x smaller buffer; fold it to 0 in that case.
 */
__device__ inline uint mcx_media_load_hi(const uint media[], uint idx) {
    return media[gcfg->bytemedia ? 0 : (idx + gcfg->dimlen.z)];
}

/**
 * @brief Tissue label of the current voxel, indexing the per-medium detected photon data (nscat/ppath/mom)
 *
 * Besides the label formats, MEDIA_LABEL_HALF stores the label in the low 14 bits next to a half
 * float, and MEDIA_2LABEL_MIX keeps the label picked by updateproperty() in the low byte; using
 * the whole voxel value as the index wrote far outside the ppath[] buffer for these two formats.
 */
__device__ inline uint mcx_detlabel(uint mediaid) {
    return (gcfg->mediaformat == MEDIA_LABEL_HALF) ? (mediaid & 0x3FFF) :
           ((gcfg->mediaformat == MEDIA_2LABEL_MIX) ? (mediaid & 0xFF) : (mediaid & MED_MASK));
}

/**
 * @brief Global variable to store the number of photon movements for debugging purposes
 */

__device__ uint gjumpdebug[1];

/**
 * @brief Pointer to the shared memory (storing photon data and spilled registers)
 */

extern __shared__ char sharedmem[];

/**
 * @brief Texture memory for storing media indices
 *
 * Tested with texture memory for media, only improved 1% speed
 * to keep code portable, use global memory for now
 * also need to change all media[idx1d] to tex1Dfetch() below
 */

//texture<uchar, 1, cudaReadModeElementType> texmedia;

/**
 * @brief Floating-point atomic addition
 */

__device__ inline OutputType atomicadd(OutputType* address, OutputType value) {
    return atomicAdd(address, value);
}

#ifdef USE_FIXEDPOINT
/**
 * @brief Add v to element i of the real (im=0) or imaginary (im=1) output plane as a 64-bit fixed-point integer
 *
 * Integer sums are exact and do not depend on the order of the additions, so they replace the float
 * double-buffer (MAX_ACCUM). A hashed dither makes the rounding to 1/gcfg->fixedscale unbiased, so deposits
 * smaller than one unit are not lost; it uses no random numbers, so photon paths are unchanged
 */
__device__ inline void mcx_accum(OutputType* field, uint64_t i, int im, float v) {
    float x = v * gcfg->fixedscale, n = floorf(x);
    uint h = (__float_as_uint(v) ^ (uint)i) * 0x9E3779B1u;
    h = (h ^ (h >> 15)) * 0x85EBCA77u;
    atomicAdd((unsigned long long*)field + i + (im ? (uint64_t)gcfg->dimlen.z * gcfg->dimlen.w : 0),
              (unsigned long long)((long long)n + ((h ^ (h >> 13)) * 2.3283064e-10f < x - n)));
}
#endif

/**
 * @brief Reset shared memory buffer to store photon partial-path data for a new photon
 * @param[in] p: pointer to the partial-path buffer
 * @param[in] maxmediatype: length of the buffer to be reset
 */

__device__ inline void clearpath(float* p, int maxmediatype) {
    uint i;

    for (i = 0; i < maxmediatype; i++) {
        p[i] = 0.f;
    }
}

#ifdef SAVE_DETECTORS

/**
 * @brief Testing which detector detects an escaping photon
 * @param[in] p0: the position of the escaping photon
 * @return the index of the photon that captures this photon; 0 if none.
 */

__device__ inline uint finddetector(MCXpos* p0) {
    uint i;

    for (i = gcfg->maxmedia + 1; i < gcfg->maxmedia + gcfg->detnum + 1; i++) {
        if ((gproperty[i].x - p0->x) * (gproperty[i].x - p0->x) +
                (gproperty[i].y - p0->y) * (gproperty[i].y - p0->y) +
                (gproperty[i].z - p0->z) * (gproperty[i].z - p0->z) < gproperty[i].w * gproperty[i].w) {
            return (gproperty[i].w < 0.f) ? 0 : i - gcfg->maxmedia;
        }
    }

    return 0;
}

__device__ inline void saveexitppath(float n_det[], float* ppath, MCXpos* p0, uint* idx1d) {
    if (gcfg->issaveref > 1) {
        if (*idx1d >= gcfg->maxdetphoton) {
            return;
        }

        uint baseaddr = (*idx1d) * gcfg->reclen;
        n_det[baseaddr] += p0->w;

        for (int i = 0; i < gcfg->maxmedia; i++) {
            n_det[baseaddr + i] += ppath[i] * p0->w;
        }
    }
}

/**
 * @brief Rotate Stokes vector s by phi
 *
 * This function represents a rotation in the clockwise direction with respect
 * to an observer looking into the direction of the photon propagation.
 *
 * @param[in] s: input Stokes parameter
 * @param[in] phi: rotation angle in radians
 * @param[out] s2: output Stokes parameter
 */

__device__ inline void rotsphi(Stokes* s, float phi, Stokes* s2) {
    float sin2phi, cos2phi;
    sincosf(2.f * phi, &sin2phi, &cos2phi);

    s2->i = s->i;
    s2->q = s->q * cos2phi + s->u * sin2phi;
    s2->u = -s->q * sin2phi + s->u * cos2phi;
    s2->v = s->v;
}

/**
 * @brief Update Stokes vector after a scattering event
 * @param[in,out] s: input and output Stokes vector
 * @param[in] theta: scattering angle in radiance
 * @param[in] phi: azimuthal angle in radiance
 * @param[in] u: incident direction cosine
 * @param[in] u2: scattering direction cosine
 * @param[in] prop: pointer to the current optical properties
 */

__device__ inline void updatestokes(Stokes* s, float theta, float phi, float3* u, float3* u2, uint* mediaid, float4* gsmatrix) {
    float costheta = cosf(theta);
    Stokes s2;
    rotsphi(s, phi, &s2);

    uint imedia = NANGLES * ((*mediaid & MED_MASK) - 1);
    uint ithedeg = floorf(theta * NANGLES * (R_PI - EPS));

    s->i = gsmatrix[imedia + ithedeg].x * s2.i + gsmatrix[imedia + ithedeg].y * s2.q;
    s->q = gsmatrix[imedia + ithedeg].y * s2.i + gsmatrix[imedia + ithedeg].x * s2.q;
    s->u = gsmatrix[imedia + ithedeg].z * s2.u + gsmatrix[imedia + ithedeg].w * s2.v;
    s->v = -gsmatrix[imedia + ithedeg].w * s2.u + gsmatrix[imedia + ithedeg].z * s2.v;

    float temp, sini, cosi, sin22, cos22;

    temp = (u2->z > -1.f && u2->z < 1.f) ? rsqrtf((1.f - costheta * costheta) * (1.f - u2->z * u2->z)) : 0.f;

    cosi = (temp == 0.f) ? 0.f : (((phi > ONE_PI && phi < TWO_PI) ? 1.f : -1.f) * (u2->z * costheta - u->z) * temp);
    cosi = fmaxf(-1.f, fminf(cosi, 1.f));

    sini = sqrtf(1.f - cosi * cosi);
    cos22 = 2.f * cosi * cosi - 1.f;
    sin22 = 2.f * sini * cosi;

    s2.i = s->i;
    s2.q = s->q * cos22 - s->u * sin22;
    s2.u = s->q * sin22 + s->u * cos22;
    s2.v = s->v;

    temp = __fdividef(1.f, s2.i);
    s->q = s2.q * temp;
    s->u = s2.u * temp;
    s->v = s2.v * temp;
    s->i = 1.f;
}

/**
 * @brief Recording detected photon information at photon termination
 * @param[in] n_det: pointer to the detector position array
 * @param[in] detectedphoton: variable in the global-mem recording the total detected photons
 * @param[in] ppath: buffer in the shared-mem to store the photon partial-pathlengths
 * @param[in] p0: the position/weight of the current photon packet
 * @param[in] v: the direction vector of the current photon packet
 * @param[in] t: random number generator (RNG) states
 * @param[in] seeddata: the RNG seed of the photon at launch, need to save for replay
 */

__device__ inline void savedetphoton(float n_det[], uint* detectedphoton, float* ppath, MCXpos* p0, MCXdir* v, Stokes* s, RandType t[RAND_BUF_LEN], RandType* seeddata, uint isdet) {
    int detid;
    detid = (isdet == OUTSIDE_VOLUME_MIN) ? -1 : (int)finddetector(p0);

    if (detid) {
        uint baseaddr = atomicAdd(detectedphoton, 1);

        if (baseaddr < gcfg->maxdetphoton) {
            uint i;

            for (i = 0; i < gcfg->issaveseed * RAND_BUF_LEN; i++) {
                seeddata[baseaddr * RAND_BUF_LEN + i] = t[i];    //< save photon seed for replay
            }

            baseaddr *= gcfg->reclen;

            if (SAVE_DETID(gcfg->savedetflag)) {
                if (gcfg->extrasrclen && gcfg->srcid <= 0) {
                    detid |= (((int)ppath[gcfg->w0offset - 1]) << 16);
                }

                n_det[baseaddr++] = detid;
            }

            for (i = 0; i < gcfg->partialdata; i++) {
                n_det[baseaddr++] = ppath[i];    //< save partial pathlength to the memory
            }

            if (SAVE_PEXIT(gcfg->savedetflag)) {
                *((float3*)(n_det + baseaddr)) = float3(p0->x, p0->y, p0->z);
                baseaddr += 3;
            }

            if (SAVE_VEXIT(gcfg->savedetflag)) {
                *((float3*)(n_det + baseaddr)) = float3(v->x, v->y, v->z);
                baseaddr += 3;
            }

            if (SAVE_W0(gcfg->savedetflag)) {
                n_det[baseaddr++] = ppath[gcfg->w0offset - 2];
            }

            if (SAVE_IQUV(gcfg->savedetflag)) {
                n_det[baseaddr++] = s->i;
                n_det[baseaddr++] = s->q;
                n_det[baseaddr++] = s->u;
                n_det[baseaddr++] = s->v;
            }
        } else if (gcfg->savedet == FILL_MAXDETPHOTON) {
            atomicSub(detectedphoton, 1);
        }
    }
}
#endif

/**
 * @brief Saving photon trajectory data for debugging purposes
 * @param[in] p: the position/weight of the current photon packet
 * @param[in] id: the global index of the photon
 * @param[in] gdebugdata: pointer to the global-memory buffer to store the trajectory info
 */

__device__ inline uint savedebugdata(MCXpos* p, uint id, float* gdebugdata, int srcid) {
    uint pos = atomicAdd(gjumpdebug, 1);

    if (pos < gcfg->maxjumpdebug) {
        pos *= MCX_DEBUG_REC_LEN + (gcfg->istrajstokes << 2);
        ((uint*)gdebugdata)[pos++] = id;
        gdebugdata[pos++] = p->x;
        gdebugdata[pos++] = p->y;
        gdebugdata[pos++] = p->z;
        gdebugdata[pos++] = p->w;
        gdebugdata[pos++] = srcid;
        return pos;
    }

    return 0;
}


/**
 * @brief Saving photon trajectory data for debugging purposes
 * @param[in] p: the position/weight of the current photon packet
 * @param[in] s: the Stokes vector for polarized light simulation
 * @param[in] id: the global index of the photon
 * @param[in] gdebugdata: pointer to the global-memory buffer to store the trajectory info
 */

__device__ inline void savedebugstokes(MCXpos* p, Stokes* s, uint id, float* gdebugdata, int srcid) {
    uint pos = savedebugdata(p, id, gdebugdata, srcid);

    if (pos > 0 && gcfg->istrajstokes) {
        gdebugdata[pos++] = s->i;
        gdebugdata[pos++] = s->q;
        gdebugdata[pos++] = s->u;
        gdebugdata[pos++] = s->v;
    }
}

/**
 * @brief A simplified nextafterf() to ensure a photon moves outside of the current voxel after each move
 * @param[in] a: a floating point number
 * @param[in] dir: 1: change 1 bit in the positive direction; 0: no change, -1: change 1 bit in the negative direction
 */

__device__ inline float mcx_nextafterf(float a, int dir) {
    union {
        float f;
        uint  i;
    } num;
    num.f = a + gcfg->maxvoidstep;     /** First, shift coordinate by 1000 to make sure values are always positive */
    num.i += dir ^ (num.i & SIGN_BIT); /** Then make 1 bit difference along the direction indicated by dir */
    return num.f - gcfg->maxvoidstep;  /** Last, undo the offset, and return */
}

/**
 * @brief Core function for photon-voxel ray-tracing
 *
 * This is the heart of the MCX simulation algorithm. It calculates the nearest intersection
 * of the ray inside the current cubic voxel.
 *
 * @param[in] p0: the x/y/z position of the current photon
 * @param[in] v: the direction vector of the photon
 * @param[in] rv: pre-computed reciprocal of the velocity vector (v)
 * @param[out] id: 0: intersect with x=x0 plane; 1: intersect with y=y0 plane; 2: intersect with z=z0 plane first
 * @return the distance to the intersection to the voxel bounding box
 */

MCX_HD inline float hitgrid(float3* p0, float3* v, float* rv, short id[4]) {
    float dist;
    float htime[3];

    //< time-of-flight to hit the wall in each direction
    htime[0] = fabsf((id[0] + (v->x > 0.f) - p0->x) * rv[0]); //< time-of-flight in x
    htime[1] = fabsf((id[1] + (v->y > 0.f) - p0->y) * rv[1]);
    htime[2] = fabsf((id[2] + (v->z > 0.f) - p0->z) * rv[2]);

    //< get the direction with the smallest time-of-flight
    dist = fminf(fminf(htime[0], htime[1]), htime[2]);
    id[3] = (dist == htime[0] ? 0 : (dist == htime[1] ? 1 : 2));

    return dist;
}

/**
 * @brief Calculating the direction vector after transmission
 *
 * This function updates the direction vector after the photon passing
 * an interface of different refrective indicex (n1/n2). Because MCX only
 * handles voxelated domain, transmission is applied only to 1 of the components,
 * and then the vector is normalized.
 *
 * @param[in,out] v: the direction vector of the photon
 * @param[in] n1: the refrective index of the voxel the photon leaves
 * @param[in] n2: the refrective index of the voxel the photon enters
 * @param[in] flipdir: 0: transmit through x=x0 plane; 1: through y=y0 plane; 2: through z=z0 plane
 */

MCX_HD inline void transmit(MCXdir* v, float n1, float n2, int flipdir) {
    float tmp0 = n1 / n2;
    v->x *= tmp0;
    v->y *= tmp0;
    v->z *= tmp0;
    (flipdir == 0) ?
    (v->x = ((tmp0 = v->y * v->y + v->z * v->z) < 1.f) ? sqrtf(1.f - tmp0) * ((v->x > 0.f) - (v->x < 0.f)) : 0.f) :
    ((flipdir == 1) ?
     (v->y = ((tmp0 = v->x * v->x + v->z * v->z) < 1.f) ? sqrtf(1.f - tmp0) * ((v->y > 0.f) - (v->y < 0.f)) : 0.f) :
     (v->z = ((tmp0 = v->x * v->x + v->y * v->y) < 1.f) ? sqrtf(1.f - tmp0) * ((v->z > 0.f) - (v->z < 0.f)) : 0.f));
    tmp0 = rsqrtf(v->x * v->x + v->y * v->y + v->z * v->z);
    v->x *= tmp0;
    v->y *= tmp0;
    v->z *= tmp0;
}

/**
 * @brief Calculating the reflection coefficient at an interface
 *
 * This function calculates the reflection coefficient at
 * an interface of different refrective indicex (n1/n2)
 *
 * @param[in] v: the direction vector of the photon
 * @param[in] n1: the refrective index of the voxel the photon leaves
 * @param[in] n2: the refrective index of the voxel the photon enters
 * @param[in] flipdir: 0: transmit through x=x0 plane; 1: through y=y0 plane; 2: through z=z0 plane
 * @return the reflection coefficient R=(Rs+Rp)/2, Rs: R of the perpendicularly polarized light, Rp: parallelly polarized light
 */

MCX_HD inline float reflectcoeff(MCXdir* v, float n1, float n2, int flipdir) {
    float Icos = fabsf((flipdir == 0) ? v->x : (flipdir == 1 ? v->y : v->z));
    float tmp0 = n1 * n1;
    float tmp1 = n2 * n2;
    float tmp2 = 1.f - tmp0 / tmp1 * (1.f - Icos * Icos); /** 1-[n1/n2*sin(si)]^2 = cos(ti)^2*/

    if (tmp2 > 0.f) { //< partial reflection
        float Re, Im, Rtotal;
        Re = tmp0 * Icos * Icos + tmp1 * tmp2;
        tmp2 = sqrtf(tmp2); /** to save one sqrt*/
        Im = 2.f * n1 * n2 * Icos * tmp2;
        Rtotal = (Re - Im) / (Re + Im); /** Rp*/
        Re = tmp1 * Icos * Icos + tmp0 * tmp2 * tmp2;
        Rtotal = (Rtotal + (Re - Im) / (Re + Im)) * 0.5f; /** (Rp+Rs)/2*/
        return Rtotal;
    } else { //< total reflection
        return 1.f;
    }
}

/**
 * @brief Loading optical properties from constant memory
 *
 * This function parses the media input and load optical properties
 * from GPU memory
 *
 * @param[out] prop: pointer to the current optical properties {mua, mus, g, n}
 * @param[in] mediaid: the media ID (32 bit) of the current voxel, format is specified in gcfg->mediaformat or cfg->mediabyte
 */

template <const int islabel, const int issvmc>
__device__ void updateproperty(Medium* prop, unsigned int& mediaid, RandType t[RAND_BUF_LEN], unsigned int idx1d,
                               uint media[], float3* p, MCXsp* nuvox, short flipdir[4]) {
    /**
     * The default mcx input volume is assumed to be 4-byte per voxel
     * (SVMC mode requires 2x 4-byte voxels for 8 data points)
     *
     * The data encoded in the voxel are parsed based on the gcfg->mediaformat flag.
     * Below, we use [s*] to represent 2-byte short integers; [h*] to represent a
     * 2-byte half-precision floating point number; [c*] to represent
     * 1-byte unsigned char integers and [i*] to represent 4-byte integers;
     * [f*] for 4-byte floating point number
     * index 0 starts from the lowest (least significant bit) end
     */
    if (islabel) { //< [i0]: traditional MCX input type - voxels store integer labels, islabel is a template const for speed
        *((float4*)(prop)) = gproperty[mediaid & MED_MASK];
    } else if (gcfg->mediaformat == MEDIA_LABEL_HALF) { //< [h1][s0]: h1: half-prec property value; highest 2bit in s0: index 0-3, low 14bit: tissue label
        union {
            unsigned int i;
#if ! defined(__CUDACC_VER_MAJOR__) || __CUDACC_VER_MAJOR__ >= 9
            __half_raw h[2];
#else
            half h[2];
#endif
            unsigned short s[2]; /**s[1]: half-prec property; s[0]: high 2bits: idx 0-3, low 14bits: tissue label*/
        } val;
        val.i = mediaid & MED_MASK;
        *((float4*)(prop)) = gproperty[val.s[0] & 0x3FFF];
        float* p = (float*)(prop);
        p[(val.s[0] & 0xC000) >> 14] = fabsf(__half2float(val.h[1]));
    } else if (gcfg->mediaformat == MEDIA_MUA_FLOAT) { //< [f0]: single-prec mua every voxel; mus/g/n uses 2nd row in gcfg.prop
        prop->mua = fabsf(*((float*)&mediaid));
        prop->n = gproperty[!(mediaid & MED_MASK) == 0].w;
    } else if (gcfg->mediaformat == MEDIA_AS_F2H || gcfg->mediaformat == MEDIA_AS_HALF) { //< [h1][h0]: h1/h0: half-prec mua/mus for every voxel; g/n uses those in cfg.prop(2,:)
        union {
            unsigned int i;
#if ! defined(__CUDACC_VER_MAJOR__) || __CUDACC_VER_MAJOR__ >= 9
            __half_raw h[2];
#else
            half h[2];
#endif
        } val;
        val.i = mediaid & MED_MASK;
        prop->mua = fabsf(__half2float(val.h[0]));
        prop->mus = fabsf(__half2float(val.h[1]));
        prop->n = gproperty[!(mediaid & MED_MASK) == 0].w;
    } else if (gcfg->mediaformat == MEDIA_ASGN_F2H) { //< [h3][h2][h1][h0]: h3/h2/h1/h0: half-prec n/g/mus/mua for every voxel
        if (idx1d == OUTSIDE_VOLUME_MIN || idx1d == OUTSIDE_VOLUME_MAX) {
            *((float4*)(prop)) = gproperty[0]; // out-of-bounds
            return;
        }

        union {
            unsigned int i[2];
#if ! defined(__CUDACC_VER_MAJOR__) || __CUDACC_VER_MAJOR__ >= 9
            __half_raw h[4];
#else
            half h[4];
#endif
        } val;

        val.i[0] = mediaid & MED_MASK;
        val.i[1] = mcx_media_load_hi(media, idx1d);
        prop->mua = fabsf(__half2float(val.h[0]));
        prop->mus = fabsf(__half2float(val.h[1]));
        prop->g = fabsf(__half2float(val.h[2]));
        prop->n = fabsf(__half2float(val.h[3]));
    } else if (gcfg->mediaformat == MEDIA_2LABEL_MIX) { //< [s1][c1][c0]: s1: (volume fraction of tissue 1)*(2^16-1), c1: tissue 1 label, c0: tissue 0 label
        union {
            unsigned int   i;
            unsigned short h[2];
            unsigned char  c[4];
        } val;
        val.i = mediaid & MED_MASK;

        if (val.h[1] > 0) {
            if ((rand_uniform01(t) * 32767.f) < val.h[1]) {
                *((float4*)(prop)) = gproperty[val.c[1]];
                mediaid >>= 8;
            } else {
                *((float4*)(prop)) = gproperty[val.c[0]];
            }

            mediaid &= 0xFFFF;
        } else {
            *((float4*)(prop)) = gproperty[val.c[0]];
        }
    } else if (gcfg->mediaformat == MEDIA_ASGN_BYTE) { //< [c3][c2][c1][c0]: c0/c1/c2/c3: interpolation ratios (scaled to 0-255) of mua/mus/g/n between cfg.prop(1,:) and cfg.prop(2,:)
        union {
            unsigned int i;
            unsigned char h[4];
        } val;
        val.i = mediaid & MED_MASK;
        prop->mua = val.h[0] * (1.f / 255.f) * (gproperty[2].x - gproperty[1].x) + gproperty[1].x;
        prop->mus = val.h[1] * (1.f / 255.f) * (gproperty[2].y - gproperty[1].y) + gproperty[1].y;
        prop->g  = val.h[2] * (1.f / 255.f) * (gproperty[2].z - gproperty[1].z) + gproperty[1].z;
        prop->n  = val.h[3] * (1.f / 127.f) * (gproperty[2].w - gproperty[1].w) + gproperty[1].w;
    } else if (gcfg->mediaformat == MEDIA_AS_SHORT) { //< [s1][s0]: s0/s1: interpolation ratios (scaled to 0-65535) of mua/mus between cfg.prop(1,:) and cfg.prop(2,:)
        union {
            unsigned int i;
            unsigned short h[2];
        } val;
        val.i = mediaid & MED_MASK;
        prop->mua = val.h[0] * (1.f / 65535.f) * (gproperty[2].x - gproperty[1].x) + gproperty[1].x;
        prop->mus = val.h[1] * (1.f / 65535.f) * (gproperty[2].y - gproperty[1].y) + gproperty[1].y;
        prop->n = gproperty[!(mediaid & MED_MASK) == 0].w;
    } else if (issvmc) { //< SVMC mode [c7][c6][c5][c4] and [c3][c2][c1][c0] stored as two 4-byte records;
        if (idx1d == OUTSIDE_VOLUME_MIN || idx1d == OUTSIDE_VOLUME_MAX) {
            *((float4*)(prop)) = gproperty[0]; // out-of-bounds
            return;
        }

        union {
            unsigned char c[8];
            unsigned int  i[2];
        } val; // c[7-6]: lower & upper label, c[5-3]: reference point, c[2-0]: normal vector

        val.i[0] = mcx_media_load_hi(media, idx1d);
        val.i[1] = mediaid & MED_MASK;
        unsigned int svpacked = (unsigned int)val.c[7] | ((unsigned int)val.c[6] << 8);

        if (val.c[6]) { // if upper label is not zero, the photon is inside a mixed voxel
            /** Extract the reference point of the intra-voxel interface*/
            float3 rp = float3(val.c[5] * (1.f / 255.f) + flipdir[0],
                               val.c[4] * (1.f / 255.f) + flipdir[1],
                               val.c[3] * (1.f / 255.f) + flipdir[2]);

            /** Extract the normal vector of the intra-voxel interface*/
            nuvox->nv = float3(val.c[2] * (2.f / 255.f) - 1, val.c[1] * (2.f / 255.f) - 1, val.c[0] * (2.f / 255.f) - 1);
            nuvox->nv = nuvox->nv * rsqrtf(dot(nuvox->nv, nuvox->nv));

            /** Precompute plane constant: dot(rp, nv) */
            nuvox->pd = dot(rp, nuvox->nv);

            /** Determine tissue label corresponding to the current photon position*/
            if (dot(*p, nuvox->nv) > nuvox->pd) {  // equivalent to dot(rp - p, nv) < 0
                *((float4*)(prop)) = gproperty[SV_UPPER(svpacked)]; // upper label
                SV_SET_ISUPPER(svpacked, 1);
                nuvox->nv = -nuvox->nv; // normal vector always points to the other side (outward-pointing)
                nuvox->pd = -nuvox->pd; // flip pd to match flipped nv
            } else {
                *((float4*)(prop)) = gproperty[SV_LOWER(svpacked)]; // lower label
                SV_SET_ISUPPER(svpacked, 0);
            }

            SV_SET_ISSPLIT(svpacked, 1);
        } else { // if upper label is zero, the photon is inside a regular voxel
            *((float4*)(prop)) = gproperty[val.c[7]]; // voxel uniquely labeled
            svpacked &= 0xFFFF; // clear issplit and isupper bits
        }

        nuvox->sv = svpacked;
    }
}

/**
 * @brief Compute intersection point between a photon path and the intra-voxel interface if present
 *
 * This function tests if a ray intersects with an in-voxel marching-cube boundary (a plane) in SVMC mode
 *
 * @param[in] p0: current position
 * @param[in] v: current photon direction
 * @param[in] prop: optical properties
 * @param[in,out] len: photon movement length, updated if intersection is found
 * @param[in,out] slen: remaining unitless scattering length, updated if intersection is found
 * @param[in] nuvox: a struct storing normal direction (nv) and a point on the plane
 * @param[in] f: photon state including total time-of-flight, number of scattering etc
 * @param[in] flipdir[0,1,2]: current voxel xi/yi/zi; flipdir[3]: 0: transmit through x=x0 plane; 1: through y=y0 plane; 2: through z=z0 plane
 */

__device__ int ray_plane_intersect(float3* p0, MCXdir* v, Medium* prop, float& len, float& slen, MCXsp* nuvox) {
    float vdotn = dot(*(float3*)v, nuvox->nv);

    if (vdotn <= 0.f) { // no intersection, as nv always points to the other side
        return 0;
    } else {
        float d0 = dot(*p0, nuvox->nv) - nuvox->pd; // signed perpendicular distance from p0 to plane
        float d1 = d0 + len * vdotn; // signed perpendicular distance from p1 to patch (avoids computing p1)

        if (d0 * d1 > 0.f) { // p0 and p1 are on the same side, no intersection
            return 0;
        } else {
            float len0 = __fdividef(len * d0, d0 - d1);
            len = (len0 > 0) ? len0 : len;
            slen = len * prop->mus * (v->nscat + 1.f > gcfg->gscatter ? (1.f - prop->g) : 1.f);
            return 1;
        }
    }
}

/**
 * @brief Perform reflection/refraction computation along mismatched intra-voxel interface
 *
 * This function returns a new direction when a ray is reflected/transmitted
 * through an in-voxel marching-cube boundary in the SVMC mode
 *
 * @param[in] n1: refractive index of the current subvolume in a split-voxel
 * @param[in,out] c0: current photon direction
 * @param[out] rv: reciprocated direction vector rv={1/c0.x,1/c0.y,1/c0.z}
 * @param[in] prop: optical properties
 * @param[in] nuvox: a struct storing normal direction (nv) and a point on the plane
 * @param[in] t: random number state for deciding reflection/transmission
 */

__device__ int reflectray(float n1, float3* c0, float3* rv, MCXsp* nuvox, Medium* prop, RandType t[RAND_BUF_LEN]) {
    /*to handle refractive index mismatch*/
    float Icos, Re, Im, Rtotal, tmp0, tmp1, tmp2, n2;

    Icos = fabsf(dot(*c0, nuvox->nv));

    n2 = SV_ISUPPER(nuvox->sv) ? gproperty[SV_UPPER(nuvox->sv)].w : gproperty[SV_LOWER(nuvox->sv)].w;

    tmp0 = n1 * n1;
    tmp1 = n2 * n2;
    tmp2 = 1.f - tmp0 / tmp1 * (1.f - Icos * Icos); /*1-[n1/n2*sin(si)]^2 = cos(ti)^2*/

    if (tmp2 > 0.f) { /*if no total internal reflection*/
        Re = tmp0 * Icos * Icos + tmp1 * tmp2; /*transmission angle*/
        tmp2 = sqrtf(tmp2); /*to save one sqrt*/
        Im = 2.f * n1 * n2 * Icos * tmp2;
        Rtotal = (Re - Im) / (Re + Im); /*Rp*/
        Re = tmp1 * Icos * Icos + tmp0 * tmp2 * tmp2;
        Rtotal = (Rtotal + (Re - Im) / (Re + Im)) * 0.5f; /*(Rp+Rs)/2*/

        if (rand_next_reflect(t) <= Rtotal) { /*do reflection*/
            *c0 += (FL3(-2.f * Icos)) * nuvox->nv;
            SV_FLIP_ISUPPER(nuvox->sv);
        } else {  /*do transmission*/
            *c0 += (FL3(-Icos)) * nuvox->nv;
            *c0 = (FL3(tmp2)) * nuvox->nv + FL3(n1 / n2) * (*c0);
            nuvox->nv = -nuvox->nv;
            nuvox->pd = -nuvox->pd; // keep pd consistent with flipped nv

            if (SV_CURLABEL(nuvox->sv) == 0) { /*transmit to background medium*/
                return 1;
            }

            *((float4*)prop) = gproperty[SV_CURLABEL(nuvox->sv)];
        }
    } else { /*total internal reflection*/
        *c0 += (FL3(-2.f * Icos)) * nuvox->nv;
        SV_FLIP_ISUPPER(nuvox->sv);
    }

    tmp0 = rsqrtf(dot(*c0, *c0));
    (*c0) = (*c0) * FL3(tmp0);
    (*rv) = float3(__fdividef(1.f, c0->x), __fdividef(1.f, c0->y), __fdividef(1.f, c0->z));
    return 0;
}

/**
 * @brief Loading optical properties from constant memory
 *
 * This function parses the media input and load optical properties
 * from GPU memory
 *
 * @param[in] mediaid: the media ID (32 bit) of the current voxel, format is specified in gcfg->mediaformat or cfg->mediabyte
 */

__device__ float getrefractiveidx(unsigned int mediaid) {
    if ((mediaid & MED_MASK) == 0) {
        return gproperty[0].w;
    }

    if (gcfg->mediaformat <= 4) {
        return gproperty[mediaid & MED_MASK].w;
    } else if (gcfg->mediaformat == MEDIA_ASGN_BYTE) {
        return 0.9f;
    } else {
        return gproperty[1].w;
    }
}

/**
 * @brief Advance photon to the 1st non-zero voxel if launched in the backgruond
 *
 * This function advances the photon to the 1st non-zero voxel along the direction
 * of v if the photon is launched outside of the cubic domain or in a zero-voxel.
 * To avoid large overhead, photon can only advance gcfg->minaccumtime steps, which
 * can be set using the --maxvoidstep flag; by default, this limit is 1000.
 *
 * @param[in] v: the direction vector of the photon
 * @param[in] n1: the refrective index of the voxel the photon leaves
 * @param[in] n2: the refrective index of the voxel the photon enters
 * @param[in] flipdir: 0: transmit through x=x0 plane; 1: through y=y0 plane; 2: through z=z0 plane
 * @return the reflection coefficient R=(Rs+Rp)/2, Rs: R of the perpendicularly polarized light, Rp: parallelly polarized light
 */

template <const int islabel, const int issvmc>
__device__ inline int skipvoid(MCXpos* p, MCXdir* v, MCXtime* f, float3* rv, uint media[], RandType t[RAND_BUF_LEN],
                               MCXsp* nuvox) {
    int count = 1, idx1d;
    short flipdir[4] = {0, 0, 0, -1};
    flipdir[0] = floorf(p->x);
    flipdir[1] = floorf(p->y);
    flipdir[2] = floorf(p->z);

    while (1) {
        if ((ushort)flipdir[0] < gcfg->maxidx.x && (ushort)flipdir[1] < gcfg->maxidx.y && (ushort)flipdir[2] < gcfg->maxidx.z) {
            idx1d = (flipdir[2] * gcfg->dimlen.y + flipdir[1] * gcfg->dimlen.x + flipdir[0]);

            if (mcx_media_load(media, idx1d) & MED_MASK) { //< if enters a non-zero voxel
                GPUDEBUG(("inside volume [%f %f %f] v=<%f %f %f>\n", p->x, p->y, p->z, v->x, v->y, v->z));
                p->x -= v->x;
                p->y -= v->y;
                p->z -= v->z;
                flipdir[0] = floorf(p->x);
                flipdir[1] = floorf(p->y);
                flipdir[2] = floorf(p->z);
                f->t -= gcfg->minaccumtime;
                idx1d = (flipdir[2] * gcfg->dimlen.y + flipdir[1] * gcfg->dimlen.x + flipdir[0]);

                GPUDEBUG(("look for entry p0=[%f %f %f] rv=[%f %f %f]\n", p->x, p->y, p->z, rv->x, rv->y, rv->z));
                count = 0;

                while (!((ushort)flipdir[0] < gcfg->maxidx.x && (ushort)flipdir[1] < gcfg->maxidx.y
                         && (ushort)flipdir[2] < gcfg->maxidx.z) || !(mcx_media_load(media, idx1d) & MED_MASK)) { // at most 3 times
                    float dist = hitgrid((float3*)p, (float3*)v, &rv->x, flipdir);
                    f->t += gcfg->minaccumtime * dist;
                    *((float3*)(p)) = float3(p->x + dist * v->x, p->y + dist * v->y, p->z + dist * v->z);

                    if (flipdir[3] == 0) {
                        flipdir[0] += (v->x > 0.f ? 1 : -1);
                    }

                    if (flipdir[3] == 1) {
                        flipdir[1] += (v->y > 0.f ? 1 : -1);
                    }

                    if (flipdir[3] == 2) {
                        flipdir[2] += (v->z > 0.f ? 1 : -1);
                    }

                    idx1d = (flipdir[2] * gcfg->dimlen.y + flipdir[1] * gcfg->dimlen.x + flipdir[0]);
                    GPUDEBUG(("entry p=[%f %f %f] flipdir=%d\n", p->x, p->y, p->z, flipdir[3]));

                    if (count++ > 3) {
                        GPUDEBUG(("fail to find entry point after 3 iterations, something is wrong, abort!!"));
                        break;
                    }
                }

                f->t = (gcfg->voidtime) ? f->t : 0.f;
                float4 htime;
                uint vmedia = mcx_media_load(media, idx1d);
                updateproperty<islabel, issvmc>((Medium*)&htime, vmedia, t, idx1d, media, (float3*)p, nuvox, flipdir);

                if (gcfg->isspecular && htime.w != gproperty[0].w) {
                    p->w *= 1.f - reflectcoeff(v, gproperty[0].w, htime.w, flipdir[3]);
                    GPUDEBUG(("transmitted intensity w=%e\n", p->w));

                    if (p->w > EPS) {
                        transmit(v, gproperty[0].w, htime.w, flipdir[3]);
                        GPUDEBUG(("transmit into volume v=<%f %f %f>\n", v->x, v->y, v->z));
                    }
                }

                GPUDEBUG(("entry from voxel [%d]\n", idx1d));
                return idx1d;
            }
        }

        if ( (p->x < 0.f) && (v->x <= 0.f) || (p->x >= gcfg->maxidx.x) && (v->x >= 0.f)
                || (p->y < 0.f) && (v->y <= 0.f) || (p->y >= gcfg->maxidx.y) && (v->y >= 0.f)
                || (p->z < 0.f) && (v->z <= 0.f) || (p->z >= gcfg->maxidx.z) && (v->z >= 0.f)) {
            return -1;
        }

        *((float4*)(p)) = float4(p->x + v->x, p->y + v->y, p->z + v->z, p->w);
        flipdir[0] = floorf(p->x);
        flipdir[1] = floorf(p->y);
        flipdir[2] = floorf(p->z);
        GPUDEBUG(("inside void [%f %f %f], voxel [%d %d %d]\n", p->x, p->y, p->z, flipdir[0], flipdir[1], flipdir[2]));
        f->t += gcfg->minaccumtime;

        if (count++ > gcfg->maxvoidstep) {
            return -1;
        }
    }
}

/**
 * @brief Compute 2D-scattering if the domain has a dimension of 1 in x/y or z
 *
 * This function performs 2D scattering calculation if the domain is only a sheet of voxels
 *
 * @param[in,out] v: the direction vector of the photon
 * @param[in] stheta: the sine of the rotation angle
 * @param[in] ctheta: the cosine of the rotation angle
 */

__device__ inline void rotatevector2d(MCXdir* v, float stheta, float ctheta) {
    if (gcfg->is2d == 1)
        *((float4*)v) = float4(
                            0.f,
                            v->y * ctheta - v->z * stheta,
                            v->y * stheta + v->z * ctheta,
                            v->nscat
                        );
    else if (gcfg->is2d == 2)
        *((float4*)v) = float4(
                            v->x * ctheta - v->z * stheta,
                            0.f,
                            v->x * stheta + v->z * ctheta,
                            v->nscat
                        );
    else if (gcfg->is2d == 3)
        *((float4*)v) = float4(
                            v->x * ctheta - v->y * stheta,
                            v->x * stheta + v->y * ctheta,
                            0.f,
                            v->nscat
                        );

    float tmp0 = rsqrtf(v->x * v->x + v->y * v->y + v->z * v->z);
    v->x *= tmp0;
    v->y *= tmp0;
    v->z *= tmp0;

    GPUDEBUG(("new dir: %10.5e %10.5e %10.5e\n", v->x, v->y, v->z));
}

/**
 * @brief Compute 3D-scattering direction vector
 *
 * This function updates the direction vector after a 3D scattering event
 *
 * @param[in,out] v: the direction vector of the photon
 * @param[in] stheta: the sine of the zenith/pole angle
 * @param[in] ctheta: the cosine of the zenith/pole angle
 * @param[in] sphi: the sine of the azimuthal angle
 * @param[in] cphi: the cosine of the azimuthal angle
 */

MCX_HD inline void rotatevector(MCXdir* v, float stheta, float ctheta, float sphi, float cphi) {
    if ( v->z > -1.f + EPS && v->z < 1.f - EPS ) {
        float tmp0 = 1.f - v->z * v->z;
        float tmp1 = stheta * rsqrtf(tmp0);
        *((float4*)v) = float4(
                            tmp1 * (v->x * v->z * cphi - v->y * sphi) + v->x * ctheta,
                            tmp1 * (v->y * v->z * cphi + v->x * sphi) + v->y * ctheta,
                            -tmp1 * tmp0 * cphi                    + v->z * ctheta,
                            v->nscat
                        );
    } else {
        *((float4*)v) = float4(stheta * cphi, stheta * sphi, (v->z > 0.f) ? ctheta : -ctheta, v->nscat);
    }

    float tmp0 = rsqrtf(v->x * v->x + v->y * v->y + v->z * v->z);
    v->x *= tmp0;
    v->y *= tmp0;
    v->z *= tmp0;

    GPUDEBUG(("new dir: %10.5e %10.5e %10.5e\n", v->x, v->y, v->z));
}

/**
 * @brief Rotate photon direction around an axis (perpendicular case)
 *
 * Assumes photon_dir is perpendicular to axis (dot product = 0)
 *
 * @param[in,out] photon_dir: the photon direction to rotate (perpendicular to axis)
 * @param[in] axis: normalized rotation axis
 * @param[in] stheta: sine of rotation angle
 * @param[in] ctheta: cosine of rotation angle
 */
MCX_HD inline void rotate_perpendicular_vector(MCXdir* photon_dir, const float3* axis, float stheta, float ctheta) {
    // Compute cross product: axis × photon_dir
    float3 cross;
    cross.x = axis->y * photon_dir->z - axis->z * photon_dir->y;
    cross.y = axis->z * photon_dir->x - axis->x * photon_dir->z;
    cross.z = axis->x * photon_dir->y - axis->y * photon_dir->x;

    // Apply Rodrigues' formula (simplified for perpendicular case):
    // v_rot = v * cos(theta) + (axis × v) * sin(theta)
    photon_dir->x = photon_dir->x * ctheta + cross.x * stheta;
    photon_dir->y = photon_dir->y * ctheta + cross.y * stheta;
    photon_dir->z = photon_dir->z * ctheta + cross.z * stheta;
}

/**
 * @brief Terminate a photon and launch a new photon according to specified source form
 *
 * This function terminates the current photon and launches a new photon according
 * to the source type selected. Currently, over a dozen source types are supported,
 * including pencil, isotropic, planar, fourierx, gaussian, zgaussian etc.
 *
 * @param[in,out] p: the 3D position and weight of the photon
 * @param[in,out] v: the direction vector of the photon
 * @param[in,out] f: the parameter vector of the photon
 * @param[in,out] s: the Stokes vector of the photon
 * @param[in,out] rv: the reciprocal direction vector of the photon (rv[i]=1/v[i])
 * @param[out] prop: the optical properties of the voxel the photon is launched into
 * @param[in,out] idx1d: the linear index of the voxel containing the photon at launch
 * @param[in] field: the 3D array to store photon weights
 * @param[in,out] mediaid: the medium index at the voxel at launch
 * @param[in,out] w0: initial weight, reset here after launch
 * @param[in] isdet: whether the previous photon being terminated lands at a detector
 * @param[in,out] ppath: pointer to the shared-mem buffer to store photon partial-path data
 * @param[in,out] n_det: array in the constant memory where detector positions are stored
 * @param[in,out] dpnum: global-mem variable where the count of detected photons are stored
 * @param[in] t: RNG state
 * @param[in,out] photonseed: RNG state stored at photon's launch time if replay is needed
 * @param[in] media: domain medium index array, read-only
 * @param[in] srcpattern: user-specified source pattern array if pattern source is used
 * @param[in] threadid: the global index of the current thread
 * @param[in] rngseed: in the replay mode, pointer to the saved detected photon seed data
 * @param[in,out] seeddata: pointer to the buffer to save detected photon seeds
 * @param[in,out] gdebugdata: pointer to the buffer to save photon trajectory positions
 * @param[in,out] gprogress: pointer to the host variable to update progress bar
 */

template <const int ispencil, const int isreflect, const int islabel, const int issvmc, const int ispolarized, const int isrfforward>
__device__ inline int launchnewphoton(MCXpos* p, MCXdir* v, Stokes* s, MCXtime* f, float3* rv, short flipdir[4], Medium* prop, uint* idx1d, OutputType* field,
                                      uint* mediaid, OutputType* w0, uint isdet, float ppath[], float n_det[], uint* dpnum,
                                      RandType t[RAND_BUF_LEN], RandType photonseed[RAND_BUF_LEN],
                                      uint media[], float srcpattern[], int threadid, RandType rngseed[], RandType seeddata[], float gdebugdata[], volatile int gprogress[],
                                      float photontof[], MCXsp* nuvox) {
    *w0 = 1.f;   //< reuse to count for launchattempt
    int canfocus = 1; //< non-zero: focusable, zero: not focusable
    MCXSrc* launchsrc = &(gcfg->src);


    /**
     * Early termination of simulation when the detphoton buffer is filled if issavedet is set to 3
     */
    if (gcfg->savedet == FILL_MAXDETPHOTON) {
        if (*dpnum >= gcfg->maxdetphoton) {
            gprogress[0] = (gcfg->threadphoton >> 1) * 4.5f;
            return 1;
        }
    }

    /**
     * First, let's terminate the current photon and perform detection calculations;
     * a thread starts with a NaN weight (no photon yet), which is skipped here by its
     * bits rather than by a comparison: under clang's -ffast-math (the HIP build) a
     * comparison is assumed never to see a NaN and is folded to true
     */
    if ((__float_as_uint(p->w) & 0x7fffffffu) <= 0x7f800000u) {
        ppath[gcfg->partialdata] += p->w; //< sum all the remaining energy

        if (gcfg->debuglevel & (MCX_DEBUG_MOVE | MCX_DEBUG_MOVE_ONLY)) {
            if (ispolarized && gcfg->istrajstokes) {
                savedebugstokes(p, s, MCX_TRAJ_ID(f->ndone, threadid), gdebugdata, (int)ppath[gcfg->w0offset - 1]);
            } else {
                savedebugdata(p, MCX_TRAJ_ID(f->ndone, threadid), gdebugdata, (int)ppath[gcfg->w0offset - 1]);
            }
        }

        if (*mediaid == 0 && *idx1d != OUTSIDE_VOLUME_MIN && *idx1d != OUTSIDE_VOLUME_MAX && gcfg->issaveref && p->w > 0.f) {
            if (gcfg->issaveref == 1) {
                int tshift = MIN(gcfg->maxgate - 1, (int)(floorf((f->t - gcfg->twin0) * gcfg->Rtstep)));

                if (gcfg->extrasrclen && gcfg->srcid < 0) {
                    tshift += ((int)ppath[gcfg->w0offset - 1] - 1) * gcfg->maxgate;
                }

                if (gcfg->srctype != MCX_SRC_PATTERN && gcfg->srctype != MCX_SRC_PATTERN3D) {
#ifdef USE_DOUBLE
                    atomicAdd(& field[*idx1d + tshift * gcfg->dimlen.z], -p->w);
#elif defined(USE_FIXEDPOINT)
                    mcx_accum(field, *idx1d + tshift * gcfg->dimlen.z, 0, -p->w);
#else
                    float oldval = atomicAdd(& field[*idx1d + tshift * gcfg->dimlen.z], -p->w);

                    if (fabsf(oldval) > MAX_ACCUM) {
                        atomicadd(& field[*idx1d + tshift * gcfg->dimlen.z], ((oldval > 0.f) ? -MAX_ACCUM : MAX_ACCUM));
                        atomicadd(& field[*idx1d + tshift * gcfg->dimlen.z + (uint64_t)gcfg->dimlen.z * gcfg->dimlen.w], ((oldval > 0.f) ? MAX_ACCUM : -MAX_ACCUM));
                    }

#endif
                } else {
                    for (int i = 0; i < gcfg->srcnum; i++) {
                        if (fabsf(ppath[gcfg->w0offset + i]) > 0.f) {
#ifdef USE_DOUBLE
                            atomicAdd(& field[(*idx1d + tshift * gcfg->dimlen.z)*gcfg->srcnum + i], -((gcfg->srcnum == 1) ? p->w : p->w * ppath[gcfg->w0offset + i]));
#elif defined(USE_FIXEDPOINT)
                            mcx_accum(field, (*idx1d + tshift * gcfg->dimlen.z) * gcfg->srcnum + i, 0, -((gcfg->srcnum == 1) ? p->w : p->w * ppath[gcfg->w0offset + i]));
#else
                            float oldval = atomicAdd(& field[(*idx1d + tshift * gcfg->dimlen.z) * gcfg->srcnum + i], -((gcfg->srcnum == 1) ? p->w : p->w * ppath[gcfg->w0offset + i]));

                            if (fabsf(oldval) > MAX_ACCUM) {
                                atomicadd(& field[(*idx1d + tshift * gcfg->dimlen.z)*gcfg->srcnum + i], ((oldval > 0.f) ? -MAX_ACCUM : MAX_ACCUM));
                                atomicadd(& field[(*idx1d + tshift * gcfg->dimlen.z)*gcfg->srcnum + i + (uint64_t)gcfg->dimlen.z * gcfg->dimlen.w], ((oldval > 0.f) ? MAX_ACCUM : -MAX_ACCUM));
                            }

#endif
                        }
                    }
                }
            } else {
                saveexitppath(n_det, ppath, p, idx1d);
            }
        }

#ifdef SAVE_DETECTORS

        // let's handle detectors here
        if (gcfg->savedet) {
            if ((isdet & DET_MASK) == DET_MASK && (*mediaid == 0 || (issvmc &&
                                                   SV_CURLABEL(nuvox->sv) == 0)) && gcfg->issaveref < 2) {
                savedetphoton(n_det, dpnum, ppath, p, v, s, photonseed, seeddata, isdet);
            }
        }

#endif
    }

#ifdef SAVE_DETECTORS

    if (gcfg->savedet) {
        clearpath(ppath, gcfg->partialdata);
    }

#endif

    /**
     * If the thread completes all assigned photons, terminate this thread.
     */
    if (gcfg->dynload) {
        if (atomicSub(&gblockphoton, 1) < 1) {
            return 1; // the block has used up its photons
        }
    } else if ((int)(f->ndone) >= (gcfg->threadphoton + (threadid < gcfg->oddphotons)) - 1) {
        return 1; // all photos complete
    }

    /**
     * If this is a replay of a detected photon, initilize the RNG with the stored seed here.
     */
    if (gcfg->seed == SEED_FROM_FILE) {
        int seedoffset = (threadid * gcfg->threadphoton + min(threadid, gcfg->oddphotons - 1) + max(0, (int)f->ndone + 1)) * RAND_BUF_LEN;

        for (int i = 0; i < RAND_BUF_LEN; i++) {
            t[i] = rngseed[seedoffset + i];
        }
    }

    if (gcfg->issaveseed) {
        copystate(t, photonseed);
    }

    if (gcfg->extrasrclen && gcfg->srcid != 1) {
        if (gcfg->srcid > 1) {
            launchsrc = (MCXSrc*)(gproperty + gcfg->maxmedia + 1 + gcfg->detnum + ((gcfg->srcid - 2) * 4));
        } else { // gcfg->srcid = 0 or -1: simulate all sources; = 0 merge all solutions; = -1 separately store each source
            ppath[gcfg->w0offset - 1] = (int)(rand_uniform01(t) * JUST_BELOW_ONE * (gcfg->extrasrclen + 1)) + 1; // borrow initial weight section of photon-sharing for storing launch src id

            if ((int)ppath[gcfg->w0offset - 1] > 1) {
                launchsrc = (MCXSrc*)(gproperty + gcfg->maxmedia + 1 + gcfg->detnum + ((int)(ppath[gcfg->w0offset - 1] - 2) * 4));
            }
        }
    }

    if (gcfg->seed == SEED_FROM_FILE && gcfg->srcid >= 1) {
        rand_uniform01(t);
    }

    /** save current source ID before ppath pointer is shifted; used for adjoint detector-source identification */
    int cur_src_id = (gcfg->extrasrclen && gcfg->srcid < 0) ? (int)ppath[gcfg->w0offset - 1] : 0;

    /**
     * In adjoint mode, detector sources are launched as disk sources, overriding position.
     * Condition: current source ID exceeds the count of original (non-detector) sources.
     * cur_src_id = 1 when simulating the source, and = 0 when simulating an adjoint src at detectors
     */
    cur_src_id = !((MCX_IS_ADJOINT_TYPE(gcfg->outputtype) || gcfg->srcid == -2) &&
                   cur_src_id > (int)(gcfg->extrasrclen + 1 - (int)gcfg->detnum));

    ppath += gcfg->partialdata;

    /**
     * Attempt to launch a new photon until success
     */
    do {
        *((float4*)p) = launchsrc->pos;
        *((float4*)v) = launchsrc->dir;
        *((float4*)f) = float4(0.f, 0.f, gcfg->minaccumtime, f->ndone);
        *idx1d = *((uint*)&launchsrc->param2.z);      /**< pre-computed 1D index of the photon at launch for pencil/isotropic beams */
        *mediaid = *((uint*)&launchsrc->param2.w);    /**< pre-computed media index of the photon at launch for pencil/isotropic beams */

        *rv = float3(launchsrc->pos.x, launchsrc->pos.y, launchsrc->pos.z); //< reuse as the origin of the src, needed for focusable sources

        if (issvmc) {
            SV_CLEAR(nuvox->sv); //< initialize the tissue type indicator under SVMC mode
        }

        if (ispolarized) {
            *((float4*)s) = gcfg->s0;
        }

        /**
         * Only one branch is taken because of template, this can reduce thread divergence
         */

        if (!ispencil) {
            switch (gcfg->srctype * cur_src_id) {
                case (MCX_SRC_PLANAR):       // a uniform square/rectangular/quadrilateral shaped area light source
                case (MCX_SRC_PATTERN):      // a square/rectangular/quadrilateral shaped area light source with intensity determined by a 2D array (0-1)
                case (MCX_SRC_PATTERN3D):    // a cubic/brick shaped 3D volumetric light source with intensity determined by a 3D array (0-1)
                case (MCX_SRC_FOURIER):      // SFDI Fourier patterns
                case (MCX_SRC_PENCILARRAY): { /*a rectangular grid over a plane*/
                    float rx = rand_uniform01(t);
                    float ry = rand_uniform01(t);
                    float rz;

                    if (gcfg->srctype == MCX_SRC_PATTERN3D) {
                        rz = rand_uniform01(t);
                        *((float4*)p) = float4(p->x + rx * launchsrc->param1.x,
                                               p->y + ry * launchsrc->param1.y,
                                               p->z + rz * launchsrc->param1.z,
                                               p->w);
                    } else {
                        *((float4*)p) = float4(p->x + rx * launchsrc->param1.x + ry * launchsrc->param2.x,
                                               p->y + rx * launchsrc->param1.y + ry * launchsrc->param2.y,
                                               p->z + rx * launchsrc->param1.z + ry * launchsrc->param2.z,
                                               p->w);
                    }

                    if (gcfg->srctype == MCX_SRC_PATTERN) { // need to prevent rx/ry=1 here
                        if (gcfg->srcnum <= 1) {
                            p->w = launchsrc->pos.w * srcpattern[(int)(ry * JUST_BELOW_ONE * launchsrc->param2.w) * (int)(launchsrc->param1.w) + (int)(rx * JUST_BELOW_ONE * launchsrc->param1.w)];
                            ppath[4] = p->w;
                        } else {
                            *((uint*)(ppath + 2)) = ((int)(ry * JUST_BELOW_ONE * launchsrc->param2.w) * (int)(launchsrc->param1.w) + (int)(rx * JUST_BELOW_ONE * launchsrc->param1.w));

                            for (int i = 0; i < gcfg->srcnum; i++) {
                                ppath[i + 4] = srcpattern[(*((uint*)(ppath + 2))) * gcfg->srcnum + i];
                            }

                            p->w = 1.f;
                        }
                    } else if (gcfg->srctype == MCX_SRC_PATTERN3D) {
                        if (gcfg->srcnum <= 1) {
                            p->w = launchsrc->pos.w * srcpattern[(int)(rz * JUST_BELOW_ONE * launchsrc->param1.z) * (int)(launchsrc->param1.y) * (int)(launchsrc->param1.x) +
                                                                          (int)(ry * JUST_BELOW_ONE * launchsrc->param1.y) * (int)(launchsrc->param1.x) + (int)(rx * JUST_BELOW_ONE * launchsrc->param1.x)];
                            ppath[4] = p->w;
                        } else {
                            *((uint*)(ppath + 2)) = ((int)(rz * JUST_BELOW_ONE * launchsrc->param1.z) * (int)(launchsrc->param1.y) * (int)(launchsrc->param1.x) +
                                                     (int)(ry * JUST_BELOW_ONE * launchsrc->param1.y) * (int)(launchsrc->param1.x) + (int)(rx * JUST_BELOW_ONE * launchsrc->param1.x));

                            for (int i = 0; i < gcfg->srcnum; i++) {
                                ppath[i + 4] = srcpattern[(*((uint*)(ppath + 2))) * gcfg->srcnum + i];
                            }

                            p->w = 1.f;
                        }
                    } else if (gcfg->srctype == MCX_SRC_FOURIER) {
                        p->w = launchsrc->pos.w * (cosf((floorf(launchsrc->param1.w) * rx + floorf(launchsrc->param2.w) * ry
                                                         + launchsrc->param1.w - floorf(launchsrc->param1.w)) * TWO_PI) * (1.f - launchsrc->param2.w + floorf(launchsrc->param2.w)) + 1.f) * 0.5f; //between 0 and 1
                    } else if (gcfg->srctype == MCX_SRC_PENCILARRAY) {
                        p->x = launchsrc->pos.x + floorf(rx * launchsrc->param1.w) * launchsrc->param1.x / (launchsrc->param1.w - 1.f) + floorf(ry * launchsrc->param2.w) * launchsrc->param2.x / (launchsrc->param2.w - 1.f);
                        p->y = launchsrc->pos.y + floorf(rx * launchsrc->param1.w) * launchsrc->param1.y / (launchsrc->param1.w - 1.f) + floorf(ry * launchsrc->param2.w) * launchsrc->param2.y / (launchsrc->param2.w - 1.f);
                        p->z = launchsrc->pos.z + floorf(rx * launchsrc->param1.w) * launchsrc->param1.z / (launchsrc->param1.w - 1.f) + floorf(ry * launchsrc->param2.w) * launchsrc->param2.z / (launchsrc->param2.w - 1.f);
                    }

                    *idx1d = (int(floorf(p->z)) * gcfg->dimlen.y + int(floorf(p->y)) * gcfg->dimlen.x + int(floorf(p->x)));

                    if (p->x < 0.f || p->y < 0.f || p->z < 0.f || p->x >= gcfg->maxidx.x || p->y >= gcfg->maxidx.y || p->z >= gcfg->maxidx.z) {
                        *mediaid = 0;
                    } else {
                        *mediaid = mcx_media_load(media, *idx1d);
                    }

                    *rv = float3(rv->x + (launchsrc->param1.x + launchsrc->param2.x) * 0.5f,
                                 rv->y + (launchsrc->param1.y + launchsrc->param2.y) * 0.5f,
                                 rv->z + (launchsrc->param1.z + launchsrc->param2.z) * 0.5f);
                    break;
                }

                case (MCX_SRC_FOURIERX):
                case (MCX_SRC_FOURIERX2D): { // [v1x][v1y][v1z][|v2|]; [kx][ky][phi0][M], unit(v0) x unit(v1)=unit(v2)
                    float rx = rand_uniform01(t);
                    float ry = rand_uniform01(t);
                    float4 v2 = launchsrc->param1;
                    // calculate v2 based on v2=|v2| * unit(v0) x unit(v1)
                    v2.w *= rsqrtf(launchsrc->param1.x * launchsrc->param1.x + launchsrc->param1.y * launchsrc->param1.y + launchsrc->param1.z * launchsrc->param1.z);
                    v2.x = v2.w * (launchsrc->dir.y * launchsrc->param1.z - launchsrc->dir.z * launchsrc->param1.y);
                    v2.y = v2.w * (launchsrc->dir.z * launchsrc->param1.x - launchsrc->dir.x * launchsrc->param1.z);
                    v2.z = v2.w * (launchsrc->dir.x * launchsrc->param1.y - launchsrc->dir.y * launchsrc->param1.x);
                    *((float4*)p) = float4(p->x + rx * launchsrc->param1.x + ry * v2.x,
                                           p->y + rx * launchsrc->param1.y + ry * v2.y,
                                           p->z + rx * launchsrc->param1.z + ry * v2.z,
                                           p->w);

                    if (gcfg->srctype == MCX_SRC_FOURIERX2D) {
                        p->w = launchsrc->pos.w * (sinf((launchsrc->param2.x * rx + launchsrc->param2.z) * TWO_PI) * sinf((launchsrc->param2.y * ry + launchsrc->param2.w) * TWO_PI) + 1.f) * 0.5f;    //between 0 and 1
                    } else {
                        p->w = launchsrc->pos.w * (cosf((launchsrc->param2.x * rx + launchsrc->param2.y * ry + launchsrc->param2.z) * TWO_PI) * (1.f - launchsrc->param2.w) + 1.f) * 0.5f;    //between 0 and 1
                    }

                    *idx1d = (int(floorf(p->z)) * gcfg->dimlen.y + int(floorf(p->y)) * gcfg->dimlen.x + int(floorf(p->x)));

                    if (p->x < 0.f || p->y < 0.f || p->z < 0.f || p->x >= gcfg->maxidx.x || p->y >= gcfg->maxidx.y || p->z >= gcfg->maxidx.z) {
                        *mediaid = 0;
                    } else {
                        *mediaid = mcx_media_load(media, *idx1d);
                    }

                    *rv = float3(rv->x + (launchsrc->param1.x + v2.x) * 0.5f,
                                 rv->y + (launchsrc->param1.y + v2.y) * 0.5f,
                                 rv->z + (launchsrc->param1.z + v2.z) * 0.5f);
                    break;
                }

                case (MCX_SRC_ADJOINT):  // special flag: when simulating an adjoint src at detector, cur_src_id=0, gcfg->srctype*cur_src_id = 0, triggers this block
                case (MCX_SRC_DISK):
                case (MCX_SRC_RING):
                case (MCX_SRC_GAUSSIAN): { // uniform disk distribution or collimated Gaussian-beam
                    // Uniform disk point picking
                    // http://mathworld.wolfram.com/DiskPointPicking.html
                    float phi, sphi, cphi, r;

                    if (gcfg->srctype == MCX_SRC_RING && (launchsrc->param1.z > 0.f ||  launchsrc->param1.w > 0.f)) {
                        phi = fabsf(launchsrc->param1.z - launchsrc->param1.w) * rand_uniform01(t) + fminf(launchsrc->param1.z, launchsrc->param1.w);
                    } else {
                        phi = TWO_PI * rand_uniform01(t);
                    }

                    // In 2D, the disk source reduces to a line segment centered at srcpos.
                    if (gcfg->srctype == MCX_SRC_DISK && gcfg->is2d) {
                        r = (2.f * rand_uniform01(t) - 1.f) * launchsrc->param1.x;

                        if (gcfg->is2d == 1) {
                            p->y += -r * v->z;
                            p->z +=  r * v->y;
                        } else if (gcfg->is2d == 2) {
                            p->x += -r * v->z;
                            p->z +=  r * v->x;
                        } else {
                            p->x += -r * v->y;
                            p->y +=  r * v->x;
                        }
                    } else {

                        sincosf(phi, &sphi, &cphi);

                        if (gcfg->srctype == MCX_SRC_DISK || cur_src_id == 0 || gcfg->srctype == MCX_SRC_RING) {
                            r = sqrtf(rand_uniform01(t) * fabsf(launchsrc->param1.x * launchsrc->param1.x - launchsrc->param1.y * launchsrc->param1.y) + launchsrc->param1.y * launchsrc->param1.y);
                        } else if (fabsf(launchsrc->dir.w) < 1e-5f || fabsf(launchsrc->param1.y) < 1e-5f) {
                            r = sqrtf(0.5f * rand_next_scatlen(t)) * launchsrc->param1.x;
                        } else {
                            r = launchsrc->param1.x * launchsrc->param1.x * M_PI / launchsrc->param1.y; //Rayleigh range
                            r = sqrtf(0.5f * rand_next_scatlen(t) * (1.f + (launchsrc->dir.w * launchsrc->dir.w / (r * r)))) * launchsrc->param1.x;
                        }

                        if ( v->z > -1.f + EPS && v->z < 1.f - EPS ) {
                            float tmp0 = 1.f - v->z * v->z;
                            float tmp1 = r * rsqrtf(tmp0);
                            *((float4*)p) = float4(
                                                p->x + tmp1 * (v->x * v->z * cphi - v->y * sphi),
                                                p->y + tmp1 * (v->y * v->z * cphi + v->x * sphi),
                                                p->z - tmp1 * tmp0 * cphi,
                                                p->w
                                            );
                            GPUDEBUG(("new dir: %10.5e %10.5e %10.5e\n", v->x, v->y, v->z));
                        } else {
                            p->x += r * cphi;
                            p->y += r * sphi;
                            GPUDEBUG(("new dir-z: %10.5e %10.5e %10.5e\n", v->x, v->y, v->z));
                        }
                    }

                    *idx1d = (int(floorf(p->z)) * gcfg->dimlen.y + int(floorf(p->y)) * gcfg->dimlen.x + int(floorf(p->x)));

                    if (p->x < 0.f || p->y < 0.f || p->z < 0.f || p->x >= gcfg->maxidx.x || p->y >= gcfg->maxidx.y || p->z >= gcfg->maxidx.z) {
                        *mediaid = 0;
                    } else {
                        *mediaid = mcx_media_load(media, *idx1d);
                    }

                    break;
                }

                case (MCX_SRC_CONE):       // uniform cone beam
                case (MCX_SRC_ISOTROPIC):  // isotropic source
                case (MCX_SRC_ARCSINE): {  // uniform distribution in zenith angle, arcsine distribution if projected in orthogonal plane
                    // Uniform point picking on a sphere
                    // http://mathworld.wolfram.com/SpherePointPicking.html
                    float ang, stheta, ctheta, sphi, cphi;
                    ang = TWO_PI * rand_uniform01(t); //next arimuth angle
                    sincosf(ang, &sphi, &cphi);

                    if (gcfg->srctype == MCX_SRC_CONE) { // a solid-angle section of a uniform sphere
                        ang = cosf(launchsrc->param1.x);
                        ang = (launchsrc->param1.y > 0.f) ? rand_uniform01(t) * launchsrc->param1.x : acos(rand_uniform01(t) * (1.0 - ang) + ang); //sine distribution
                    } else {
                        if (gcfg->srctype == MCX_SRC_ISOTROPIC) { // uniform sphere
                            ang = acosf(2.f * rand_uniform01(t) - 1.f);    //sine distribution
                        } else {
                            ang = ONE_PI * rand_uniform01(t);    //uniform distribution in zenith angle, arcsine
                        }
                    }

                    sincosf(ang, &stheta, &ctheta);
                    rotatevector(v, stheta, ctheta, sphi, cphi);
                    canfocus = 0;
                    break;
                }

                case (MCX_SRC_ZGAUSSIAN): { // angular Gaussian (zenith angle of the incident beam)
                    float ang, stheta, ctheta, sphi, cphi;
                    ang = TWO_PI * rand_uniform01(t); //next arimuth angle
                    sincosf(ang, &sphi, &cphi);
                    ang = sqrtf(2.f * rand_next_scatlen(t)) * (1.f - 2.f * rand_uniform01(t)) * launchsrc->param1.x;
                    sincosf(ang, &stheta, &ctheta);
                    rotatevector(v, stheta, ctheta, sphi, cphi);
                    canfocus = 0;
                    break;
                }

                case (MCX_SRC_HYPERBOLOID_GAUSSIAN): { // hyperboloid gaussian beam, patch submitted by Gijs Buist (https://groups.google.com/g/mcx-users/c/wauKd1IbEJE/m/_7AQPgFYAAAJ)
                    float sphi, cphi;
                    float r = TWO_PI * rand_uniform01(t);
                    sincosf(r, &sphi, &cphi);

                    r = sqrtf(0.5f * rand_next_scatlen(t)) * launchsrc->param1.x;

                    /** parameter to generate photon path from coordinates at focus (depends on focal distance and rayleigh range) */
                    rv->x = __fdividef(-launchsrc->param1.y, launchsrc->param1.z);
                    rv->y = rsqrtf(r * r + launchsrc->param1.z * launchsrc->param1.z);

                    /** if beam direction is along +z or -z direction */
                    *((float4*)p) = float4(r * (cphi - rv->x * sphi), r * (sphi + rv->x * cphi), 0.f, p->w); // position displacement from srcpos
                    *rv = float3(-r * sphi * rv->y, r * cphi * rv->y, launchsrc->param1.z * rv->y); // photon dir. w.r.t the beam dir. v

                    /** if beam dir. is not +z or -z, compute photon position and direction after rotation */
                    if ( v->z > -1.f + EPS && v->z < 1.f - EPS ) {
                        r = 1.f - v->z * v->z;
                        float stheta = sqrtf(r);
                        r = rsqrtf(r);
                        cphi = v->x * r;
                        sphi = v->y * r;

                        /** photon position displacement after rotation */
                        *((float4*)p) = float4(p->x * cphi * v->z - p->y * sphi, p->x * sphi * v->z + p->y * cphi, -p->x * stheta, p->w);

                        /** photon direction after rotation */
                        *((float4*)v) = float4(rv->x * cphi * v->z - rv->y * sphi + rv->z * cphi * stheta,
                                               rv->x * sphi * v->z + rv->y * cphi + rv->z * sphi * stheta,
                                               -rv->x * stheta + rv->z * v->z,
                                               v->nscat);
                        GPUDEBUG(("new dir: %10.5e %10.5e %10.5e\n", v->x, v->y, v->z));
                    } else {
                        *((float4*)v) = float4(rv->x, rv->y, (v->z > 0.f) ? rv->z : -rv->z, v->nscat);
                        GPUDEBUG(("new dir-z: %10.5e %10.5e %10.5e\n", v->x, v->y, v->z));
                    }

                    /** compute final launch position and update medium label */
                    *((float4*)p) = float4(p->x + launchsrc->pos.x, p->y + launchsrc->pos.y, p->z + launchsrc->pos.z, p->w);
                    *idx1d = (int(floorf(p->z)) * gcfg->dimlen.y + int(floorf(p->y)) * gcfg->dimlen.x + int(floorf(p->x)));

                    if (p->x < 0.f || p->y < 0.f || p->z < 0.f || p->x >= gcfg->maxidx.x || p->y >= gcfg->maxidx.y || p->z >= gcfg->maxidx.z) {
                        *mediaid = 0;
                    } else {
                        *mediaid = mcx_media_load(media, *idx1d);
                    }

                    canfocus = 0;
                    break;
                }

                case (MCX_SRC_LINE):  // uniformally emitting line source, emitting cylindrically
                case (MCX_SRC_SLIT): { // a line source emitting only along a specified direction, like a light sheet
                    float r = rand_uniform01(t);
                    *((float4*)p) = float4(p->x + r * launchsrc->param1.x,
                                           p->y + r * launchsrc->param1.y,
                                           p->z + r * launchsrc->param1.z,
                                           p->w);

                    if (gcfg->srctype == MCX_SRC_LINE) {
                        float sphi, cphi;
                        r = rsqrtf(launchsrc->param1.x * launchsrc->param1.x + launchsrc->param1.y * launchsrc->param1.y + launchsrc->param1.z * launchsrc->param1.z);

                        if (launchsrc->param2.x > 0.f) {
                            *rv = float3(launchsrc->param1.x * r, launchsrc->param1.y * r, launchsrc->param1.z * r);
                            r = v->x * rv->x + v->y * rv->y + v->z * rv->z;
                            *((float4*)v) = float4(v->x - r * rv->x, v->y - r * rv->y, v->z - r * rv->z, v->nscat);
                            r = rsqrtf(v->x * v->x + v->y * v->y + v->z * v->z);
                            *((float4*)v) = float4(v->x * r, v->y * r, v->z * r, v->nscat);
                            r = launchsrc->param2.x * (2.f * rand_uniform01(t) - 1.f); // azimuthal angle
                            sincosf(r, &sphi, &cphi); // y=sin(phi), x=cos(phi)
                            rotate_perpendicular_vector(v, rv, sphi, cphi);
                        } else {
                            *((float4*)v) = float4(launchsrc->param1.x * r, launchsrc->param1.y * r, launchsrc->param1.z * r, v->nscat);
                            r = TWO_PI * rand_uniform01(t); // azimuthal angle
                            sincosf(r, &sphi, &cphi); // y=sin(phi), x=cos(phi)
                            rotatevector(v, 1.f, 0.f, sphi, cphi);
                        }
                    } else if (launchsrc->param2.x > 0.f || launchsrc->param2.y > 0.f) {
                        float sphi, cphi;
                        r = TWO_PI * rand_uniform01(t);
                        sincosf(r, &sphi, &cphi);
                        r = sqrtf(2.f * rand_next_scatlen(t));
                        // gaussian broadening factor in the direction perpendicular to both slit and v directions
                        cphi *= launchsrc->param2.x * r;
                        // gaussian broadening factor in the direction of the slit (srcparam1.x/y/z)
                        sphi *= launchsrc->param2.y * r;
                        sphi *= rsqrt(launchsrc->param1.x * launchsrc->param1.x + launchsrc->param1.y * launchsrc->param1.y + launchsrc->param1.z * launchsrc->param1.z);
                        *rv = float3(launchsrc->param1.y * v->z - launchsrc->param1.z * v->y,
                                     launchsrc->param1.z * v->x - launchsrc->param1.x * v->z,
                                     launchsrc->param1.x * v->y - launchsrc->param1.y * v->x);
                        cphi *= rsqrt(rv->x * rv->x + rv->y * rv->y + rv->z * rv->z);
                        v->x += cphi * rv->x + sphi * launchsrc->param1.x;
                        v->y += cphi * rv->y + sphi * launchsrc->param1.y;
                        v->z += cphi * rv->z + sphi * launchsrc->param1.z;
                        r = rsqrt(v->x * v->x + v->y * v->y + v->z * v->z);
                        v->x *= r;
                        v->y *= r;
                        v->z *= r;
                    }


                    *idx1d = (int(floorf(p->z)) * gcfg->dimlen.y + int(floorf(p->y)) * gcfg->dimlen.x + int(floorf(p->x)));

                    if (p->x < 0.f || p->y < 0.f || p->z < 0.f || p->x >= gcfg->maxidx.x || p->y >= gcfg->maxidx.y || p->z >= gcfg->maxidx.z) {
                        *mediaid = 0;
                    } else {
                        *mediaid = mcx_media_load(media, *idx1d);
                    }

                    *rv = float3(launchsrc->pos.x + (launchsrc->param1.x) * 0.5f,
                                 launchsrc->pos.y + (launchsrc->param1.y) * 0.5f,
                                 launchsrc->pos.z + (launchsrc->param1.z) * 0.5f);
                    canfocus = (gcfg->srctype == MCX_SRC_SLIT);
                    break;
                }
            }

            if (fabsf(p->w) <= gcfg->minenergy) {
                continue;
            }

            if (gcfg->nangle) {
                /**
                 * If angleinvcdf is defined, use user defined launch zenith angle distribution
                 */

                float ang, stheta, ctheta, sphi, cphi;

                if (launchsrc->dir.w > 0.f) { // if focal-length > 0, no interpolation, just read the angleinvcdf value
                    ang = fminf(rand_uniform01(t) * gcfg->nangle, gcfg->nangle - EPS);
                    cphi = ((float*)(sharedmem))[(int)(ang) + gcfg->nphaselen];
                } else { // odd number length, interpolate between neigboring values
                    ang = fminf(rand_uniform01(t) * (gcfg->nangle - 1), gcfg->nangle - 1 - EPS);
                    sphi = ang - ((int)ang);
                    cphi = ((1.f - sphi) * (((float*)(sharedmem))[((int)ang >= gcfg->nangle - 1 ? gcfg->nangle - 1 : (int)(ang)) + gcfg->nphaselen]) +
                            sphi * (((float*)(sharedmem))[((int)ang + 1 >= gcfg->nangle - 1 ? gcfg->nangle - 1 : (int)(ang) + 1) + gcfg->nphaselen]));
                }

                cphi *= ONE_PI; // next zenith angle computed based on angleinvcdf
                sincosf(cphi, &stheta, &ctheta);
                ang = TWO_PI * rand_uniform01(t); //next arimuth angle
                sincosf(ang, &sphi, &cphi);

                if (launchsrc->dir.w < 1.5f && launchsrc->dir.w >= 0.f) {
                    *((float4*)v) = launchsrc->dir;
                }

                rotatevector(v, stheta, ctheta, sphi, cphi);
            } else if (canfocus) {
                /**
                 * If beam focus is set, determine the incident angle
                 */

                if (isnan(launchsrc->dir.w)) { // isotropic if focal length is nan
                    float ang, stheta, ctheta, sphi, cphi;
                    ang = TWO_PI * rand_uniform01(t); //next arimuth angle
                    sincosf(ang, &sphi, &cphi);
                    ang = acosf(2.f * rand_uniform01(t) - 1.f); //sine distribution
                    sincosf(ang, &stheta, &ctheta);
                    rotatevector(v, stheta, ctheta, sphi, cphi);
                } else if (launchsrc->dir.w < 0.f && isinf(launchsrc->dir.w)) { // lambertian (cosine distribution) if focal length is -inf
                    float ang, stheta, ctheta, sphi, cphi;

                    if (gcfg->is2d) {
                        // Cosine-weighted sampling over a semicircle.
                        ang = asinf(2.f * rand_uniform01(t) - 1.f);
                        sincosf(ang, &stheta, &ctheta);
                        rotatevector2d(v, stheta, ctheta);
                    } else {
                        ang = TWO_PI * rand_uniform01(t); //next arimuth angle
                        sincosf(ang, &sphi, &cphi);
                        stheta = sqrtf(rand_uniform01(t));
                        ctheta = sqrtf(1.f - stheta * stheta);
                        rotatevector(v, stheta, ctheta, sphi, cphi);
                    }
                } else if (launchsrc->dir.w != 0.f) {
                    float Rn2 = (launchsrc->dir.w > 0.f) - (launchsrc->dir.w < 0.f);
                    rv->x += launchsrc->dir.w * v->x;
                    rv->y += launchsrc->dir.w * v->y;
                    rv->z += launchsrc->dir.w * v->z;
                    v->x = Rn2 * (rv->x - p->x);
                    v->y = Rn2 * (rv->y - p->y);
                    v->z = Rn2 * (rv->z - p->z);
                    Rn2 = rsqrtf(v->x * v->x + v->y * v->y + v->z * v->z); // normalize
                    v->x *= Rn2;
                    v->y *= Rn2;
                    v->z *= Rn2;
                }
            }
        }

        /**
         * Compute the reciprocal of the velocity vector
         */
        *rv = float3(__fdividef(1.f, v->x), __fdividef(1.f, v->y), __fdividef(1.f, v->z));

        /**
         * If a photon is launched outside of the box, or inside a zero-voxel, move it until it hits a non-zero voxel
         */
        if ((*mediaid & MED_MASK) == 0) {
            int idx = skipvoid<islabel, issvmc>(p, v, f, rv, media, t, nuvox); /** specular reflection of the bbx is taken care of here*/

            if (idx >= 0) {
                *idx1d = idx;
                *mediaid = mcx_media_load(media, *idx1d);
            }
        }

        flipdir[0] = floorf(p->x);
        flipdir[1] = floorf(p->y);
        flipdir[2] = floorf(p->z);

        *w0 += 1.f;
        GPUDEBUG(("retry %f: mediaid=%d idx=%d w0=%e\n", *w0, *mediaid, *idx1d, p->w));

        /**
         * if launch attempted for over 1000 times, stop trying and return
         */
        if (*w0 > gcfg->maxvoidstep) {
            return -1;    // launch failed
        }
    } while ((*mediaid & MED_MASK) == 0 || fabsf(p->w) <= gcfg->minenergy);

    /**
     * Now a photon is successfully launched, perform necssary initialization for a new trajectory
     */
    f->ndone++;
    updateproperty<islabel, issvmc>(prop, *mediaid, t, *idx1d, media, (float3*)p, nuvox, flipdir);

    if (gcfg->debuglevel & (MCX_DEBUG_MOVE | MCX_DEBUG_MOVE_ONLY)) {
        if (ispolarized && gcfg->istrajstokes) {
            savedebugstokes(p, s, MCX_TRAJ_ID(f->ndone, threadid), gdebugdata, (int)ppath[3]);
        } else {
            savedebugdata(p, MCX_TRAJ_ID(f->ndone, threadid), gdebugdata, (int)ppath[3]);
        }
    }

    /**
     * total energy enters the volume. for diverging/converting
     * beams, this is less than nphoton due to specular reflection
     * loss. This is different from the wide-field MMC, where the
     * total launched energy includes the specular reflection loss
     */
    ppath[1] += p->w;
    *w0 = p->w;
    ppath[2] = ((gcfg->srcnum > 1) ? ppath[2] : p->w); // store initial weight
    v->nscat = EPS;

    if ((gcfg->outputtype == otRF || gcfg->outputtype == otRFmus) && !isrfforward) { // RF replay only (not RF forward)
        f->pathlen = photontof[(threadid * gcfg->threadphoton + min(threadid, gcfg->oddphotons - 1) + (int)f->ndone)];
        sincosf(gcfg->omega * f->pathlen, ppath + 5 + gcfg->srcnum, ppath + 4 + gcfg->srcnum);
    }

    f->pathlen = 0.f;

    /**
     * If a progress bar is needed, only sum completed photons from the 1st, last and middle threads to determine progress bar
     */
    if ((gcfg->debuglevel & MCX_DEBUG_PROGRESS) && ((int)(f->ndone) & 1) && (threadid == 0 || threadid == blockDim.x * gridDim.x - 1
            || threadid == ((blockDim.x * gridDim.x) >> 2) || threadid == (((blockDim.x * gridDim.x) >> 1) + ((blockDim.x * gridDim.x) >> 2))
            || threadid == ((blockDim.x * gridDim.x) >> 1))) { //< use the 1st, middle and last thread for progress report
        gprogress[0]++;
    }

    return 0;
}


/**
 * @brief A stand-alone kernel to test random number generators
 *
 * This function fills the domain with the random numbers generated from
 * the GPU. One can use this function to dump RNG values and test for quality.
 * use -D R in the command line to enable this output.
 *
 * @param[out] field: the array to be filled with RNG values
 * @param[in] n_seed: the seed to the RNG
 */

__global__ void mcx_test_rng(float field[], uint n_seed[]) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int i;
    int len = gcfg->maxidx.x * gcfg->maxidx.y * gcfg->maxidx.z * (int)((gcfg->twin1 - gcfg->twin0) * gcfg->Rtstep + 0.5f);
    RandType t[RAND_BUF_LEN];

    gpu_rng_init(t, n_seed, idx);

    for (i = 0; i < len; i++) {
        field[i] = rand_uniform01(t);
    }
}

/**
 * @brief Device helper: compute CW (time-integrated) fluence sum for one voxel and one source/detector slot.
 *
 * Sums all time-gate contributions for voxel index @p vox and slot index @p slot.
 * Layout: field[vox + (t + slot*maxgate)*dimxyz].
 */
__device__ static inline float mcx_cw_sum(const OutputType* field, unsigned int vox, unsigned int slot,
        unsigned int maxgate, unsigned int dimxyz) {
    float sum = 0.f;

    for (unsigned int t = 0; t < maxgate; t++) {
        sum += (float)field[vox + (size_t)(t + slot * maxgate) * dimxyz];
    }

    return sum;
}

/**
 * @brief Device helper: 2nd-order finite-difference gradient in one direction (in voxel units, no 1/h factor).
 *
 * Uses 2nd-order central differences at interior points, and 2nd-order forward/backward
 * one-sided differences at the domain edges (i==0 or i==N-1).
 * For N==1 returns 0; for N==2 falls back to 1st-order differences.
 * The caller must scale by 1/unitinmm to convert from voxel units to physical units.
 *
 * @param field     field array (real or imag part)
 * @param vox       flat voxel index (ix + iy*Nx + iz*Nx*Ny)
 * @param slot      source/detector slot index
 * @param maxgate   number of time gates
 * @param dimxyz    Nx*Ny*Nz
 * @param i         coordinate of vox in direction dir (0-based)
 * @param N         domain size in direction dir
 * @param stride    voxel stride in direction dir (1, Nx, or Nx*Ny)
 */
__device__ static inline float mcx_fd_grad(const OutputType* field, unsigned int vox, unsigned int slot,
        unsigned int maxgate, unsigned int dimxyz,
        unsigned int i, unsigned int N, unsigned int stride) {
    if (N <= 1) {
        return 0.f;
    }

    float f0 = mcx_cw_sum(field, vox, slot, maxgate, dimxyz);

    if (i == 0) {
        float fp1 = mcx_cw_sum(field, vox + stride, slot, maxgate, dimxyz);

        if (N == 2) {
            return fp1 - f0;
        }

        float fp2 = mcx_cw_sum(field, vox + 2 * stride, slot, maxgate, dimxyz);
        return (-3.f * f0 + 4.f * fp1 - fp2) * 0.5f;
    } else if (i == N - 1) {
        float fm1 = mcx_cw_sum(field, vox - stride, slot, maxgate, dimxyz);

        if (N == 2) {
            return f0 - fm1;
        }

        float fm2 = mcx_cw_sum(field, vox - 2 * stride, slot, maxgate, dimxyz);
        return (fm2 - 4.f * fm1 + 3.f * f0) * 0.5f;
    } else {
        float fp1 = mcx_cw_sum(field, vox + stride, slot, maxgate, dimxyz);
        float fm1 = mcx_cw_sum(field, vox - stride, slot, maxgate, dimxyz);
        return (fp1 - fm1) * 0.5f;
    }
}

/**
 * @brief Adjoint D-coefficient Jacobian kernel: dot product of gradients of source and detector fluences.
 *
 * For each voxel and channel (s,d), computes J_D(s,d) = ∇φ_src · ∇φ_det, where gradients are in voxel units
 * (caller must multiply by unitinmm to convert: J_D_physical = J_D_kernel * unitinmm).
 * For RF (complex) fields the complex dot product is computed:
 *   Re(J_D) = ∇Re(φ_src)·∇Re(φ_det) − ∇Im(φ_src)·∇Im(φ_det)
 *   Im(J_D) = ∇Re(φ_src)·∇Im(φ_det) + ∇Im(φ_src)·∇Re(φ_det)
 *
 * @param[in]  gfield_re  real field [dimxyz * maxgate * (Ns+Nd)]
 * @param[in]  gfield_im  imag field same layout, or NULL for CW
 * @param[out] gadjoint   output: real [0..adjointlen), imag [adjointlen..2*adjointlen) when RF
 * @param[in]  dimxyz     Nx*Ny*Nz
 * @param[in]  maxgate    number of time gates
 * @param[in]  Ns         number of original sources
 * @param[in]  gsdmap     0-based (source, detector) index pair of each output channel, 2*nch values
 * @param[in]  nch        number of channels (Ns*Nd, or the rows of cfg.sdmap)
 * @param[in]  Nx         domain size in x
 * @param[in]  Ny         domain size in y
 */
__global__ void mcx_adjoint_dcoeff_kernel(OutputType* gfield_re, OutputType* gfield_im,
        float* gadjoint,
        unsigned int dimxyz, unsigned int maxgate,
        unsigned int Ns, const unsigned int* gsdmap, unsigned int nch,
        unsigned int Nx, unsigned int Ny) {
    unsigned int vox = blockIdx.x * blockDim.x + threadIdx.x;

    if (vox >= dimxyz) {
        return;
    }

    unsigned int Nxy = Nx * Ny;
    unsigned int Nz  = dimxyz / Nxy;
    unsigned int ix  = vox % Nx;
    unsigned int iy  = (vox / Nx) % Ny;
    unsigned int iz  = vox / Nxy;

    size_t adjointlen = (size_t)dimxyz * nch;
    unsigned int lasts = 0xFFFFFFFFu;
    float gsx_re = 0.f, gsy_re = 0.f, gsz_re = 0.f, gsx_im = 0.f, gsy_im = 0.f, gsz_im = 0.f;

    /* one output per channel (source-detector pair of gsdmap); the source gradient is reused
       while consecutive channels share the source */
    for (unsigned int c = 0; c < nch; c++) {
        unsigned int s = gsdmap[c << 1], d = gsdmap[(c << 1) + 1];

        if (s != lasts) {
            gsx_re = mcx_fd_grad(gfield_re, vox, s, maxgate, dimxyz, ix, Nx, 1);
            gsy_re = mcx_fd_grad(gfield_re, vox, s, maxgate, dimxyz, iy, Ny, Nx);
            gsz_re = mcx_fd_grad(gfield_re, vox, s, maxgate, dimxyz, iz, Nz, Nxy);

            if (gfield_im) {
                gsx_im = mcx_fd_grad(gfield_im, vox, s, maxgate, dimxyz, ix, Nx, 1);
                gsy_im = mcx_fd_grad(gfield_im, vox, s, maxgate, dimxyz, iy, Ny, Nx);
                gsz_im = mcx_fd_grad(gfield_im, vox, s, maxgate, dimxyz, iz, Nz, Nxy);
            }

            lasts = s;
        }

        float gdx_re = mcx_fd_grad(gfield_re, vox, Ns + d, maxgate, dimxyz, ix, Nx, 1);
        float gdy_re = mcx_fd_grad(gfield_re, vox, Ns + d, maxgate, dimxyz, iy, Ny, Nx);
        float gdz_re = mcx_fd_grad(gfield_re, vox, Ns + d, maxgate, dimxyz, iz, Nz, Nxy);

        size_t out_idx = vox + (size_t)c * dimxyz;
        gadjoint[out_idx] = gsx_re * gdx_re + gsy_re * gdy_re + gsz_re * gdz_re;

        if (gfield_im) {
            float gdx_im = mcx_fd_grad(gfield_im, vox, Ns + d, maxgate, dimxyz, ix, Nx, 1);
            float gdy_im = mcx_fd_grad(gfield_im, vox, Ns + d, maxgate, dimxyz, iy, Ny, Nx);
            float gdz_im = mcx_fd_grad(gfield_im, vox, Ns + d, maxgate, dimxyz, iz, Nz, Nxy);

            gadjoint[out_idx] -= gsx_im * gdx_im + gsy_im * gdy_im + gsz_im * gdz_im;
            gadjoint[out_idx + adjointlen] = gsx_re * gdx_im + gsy_re * gdy_im + gsz_re * gdz_im
                                             + gsx_im * gdx_re + gsy_im * gdy_re + gsz_im * gdz_re;
        }
    }
}

/**
 * @brief Adjoint output computation kernel: multiply source and detector fluences per voxel
 *
 * For each voxel, this kernel:
 *   1. Integrates all time gates into a CW fluence per source/detector
 *   2. For each source-detector pair (channel) in gsdmap, computes the (complex) product of CW fluences
 *
 * @param[in]  gfield_re  merged real field [dimxyz * maxgate * (Ns+Nd)], shadow already summed
 * @param[in]  gfield_im  merged imag field same layout, or NULL for CW (non-RF) mode
 * @param[out] gadjoint   output buffer: real part [0..adjointlen), imag part [adjointlen..2*adjointlen) when RF
 * @param[in]  dimxyz     total number of voxels (Nx*Ny*Nz)
 * @param[in]  maxgate    number of time gates
 * @param[in]  Ns         number of original (non-detector) sources
 * @param[in]  gsdmap     0-based (source, detector) index pair of each output channel, 2*nch values
 * @param[in]  nch        number of channels (Ns*Nd, or the rows of cfg.sdmap)
 */
__global__ void mcx_adjoint_kernel(OutputType* gfield_re, OutputType* gfield_im,
                                   float* gadjoint,
                                   unsigned int dimxyz, unsigned int maxgate,
                                   unsigned int Ns, const unsigned int* gsdmap, unsigned int nch) {
    unsigned int vox = blockIdx.x * blockDim.x + threadIdx.x;

    if (vox >= dimxyz) {
        return;
    }

    size_t adjointlen = (size_t)dimxyz * nch;
    unsigned int lasts = 0xFFFFFFFFu;
    float cw_src_re = 0.f, cw_src_im = 0.f;

    /* one output per channel (source-detector pair of gsdmap); the time-integrated source
       fluence is reused while consecutive channels share the source */
    for (unsigned int c = 0; c < nch; c++) {
        unsigned int s = gsdmap[c << 1], d = gsdmap[(c << 1) + 1];

        if (s != lasts) {
            cw_src_re = 0.f;
            cw_src_im = 0.f;

            for (unsigned int t = 0; t < maxgate; t++) {
                size_t idx = vox + (size_t)(t + s * maxgate) * dimxyz;
                cw_src_re += (float)gfield_re[idx];

                if (gfield_im) {
                    cw_src_im += (float)gfield_im[idx];
                }
            }

            lasts = s;
        }

        float cw_det_re = 0.f, cw_det_im = 0.f;

        for (unsigned int t = 0; t < maxgate; t++) {
            size_t idx = vox + (size_t)(t + (Ns + d) * maxgate) * dimxyz;
            cw_det_re += (float)gfield_re[idx];

            if (gfield_im) {
                cw_det_im += (float)gfield_im[idx];
            }
        }

        size_t out_idx = vox + (size_t)c * dimxyz;
        gadjoint[out_idx] = cw_src_re * cw_det_re - cw_src_im * cw_det_im;

        if (gfield_im) {
            gadjoint[out_idx + adjointlen] = cw_src_re * cw_det_im + cw_src_im * cw_det_re;
        }
    }
}

/**
 * @brief The core Monte Carlo photon simulation kernel (!!!Important!!!)
 *
 * This is the core Monte Carlo simulation kernel, please see Fig. 1 in Fang2009.
 * everything in the GPU kernels is in grid-unit. To convert back to length, use
 * cfg->unitinmm (scattering/absorption coeff, T, speed etc)
 *
 * @param[in] media: domain medium index array, read-only
 * @param[out] field: the 3D/4D array where the fluence/energy-deposit are accummulated
 * @param[in,out] genergy: the array storing the total launched and escaped energy for each thread
 * @param[in] n_seed: the seed to the RNG of this thread
 * @param[in,out] n_pos: the initial position state of the photon for each thread
 * @param[in,out] n_dir: the initial direction state of the photon for each thread
 * @param[in,out] n_len: the initial parameter state of the photon for each thread
 * @param[in,out] detectedphoton: the buffer where the detected photon data are stored
 * @param[in] srcpattern: user-specified source pattern array if pattern source is used
 * @param[in] replayweight: the pre-computed detected photon weight for replay
 * @param[in] photontof: the pre-computed detected photon time-of-fly for replay
 * @param[in,out] seeddata: pointer to the buffer to save detected photon seeds
 * @param[in,out] gdebugdata: pointer to the buffer to save photon trajectory positions
 * @param[in,out] gprogress: pointer to the host variable to update progress bar
 */

template <const int ispencil, const int isreflect, const int islabel, const int issvmc, const int ispolarized, const int isrfforward>
__global__ void mcx_main_loop(uint media[], OutputType field[], float genergy[], uint n_seed[],
                              float4 n_pos[], float4 n_dir[], float4 n_len[], float n_det[], uint detectedphoton[],
                              float srcpattern[], float replayweight[], float photontof[], int photondetid[],
                              RandType* seeddata, float* gdebugdata, float* ginvcdf, float* gangleinvcdf, float4* gsmatrix, volatile int* gprogress) {

    /** the 1D index of the current thread */
    int idx = blockDim.x * blockIdx.x + threadIdx.x;

    MCXpos  p = {0.f, 0.f, 0.f, CUDA_NAN_F}; //< Photon position state: {x,y,z}: coordinates in grid unit, w:packet weight
    MCXdir  v = {0.f, 0.f, 0.f, 0.f}; //< Photon direction state: {x,y,z}: unitary direction vector in grid unit, nscat:total scat event
    MCXtime f = {0.f, 0.f, 0.f, -1.f}; //< Photon parameter state: pscat: remaining scattering probability,t: photon elapse time, pathlen: total pathlen in one voxel, ndone: completed photons

    MCXsp nuvox;
    Stokes s;

    unsigned char testint = 0; //< flag used under SVMC mode: if a ray-interface intersection test is needed along current photon path
    unsigned char hitintf = 0; //< flag used under SVMC mode: if a photon path hit the intra-voxel interface inside a mixed voxel

    uint idx1d, idx1dold;    //< linear index to the current voxel in the media array

    uint  mediaid = *((uint*)(&gcfg->src.param2.w));
    uint  mediaidold = 0;
    int   isdet = 0;
    float  n1;               //< reflection var
    float3 rv;               //< reciprocal velocity

    RandType t[RAND_BUF_LEN];
    Medium prop;

    float len;
    OutputType w0;
    float w_re = 0.f, w_im = 0.f;    /**< complex photon weight for RF forward */
    float w0_re = 0.f, w0_im = 0.f;  /**< complex weight at start of current voxel segment */
    short flipdir[4] = {0, 0, 0, -1};

    float* ppath = (float*)(sharedmem);

    /**
     *  Load use-defined phase function (inversion of CDF) to the shared memory (first gcfg->nphase floats)
     */
    if (gcfg->nphase) {
        idx1d = gcfg->nphase / blockDim.x;

        for (idx1dold = 0; idx1dold < idx1d; idx1dold++) {
            ppath[threadIdx.x * idx1d + idx1dold] = ginvcdf[threadIdx.x * idx1d + idx1dold];
        }

        if (gcfg->nphase - (idx1d * blockDim.x) > 0 && threadIdx.x == 0) {
            for (idx1dold = 0; idx1dold < gcfg->nphase - (idx1d * blockDim.x) ; idx1dold++) {
                ppath[blockDim.x * idx1d + idx1dold] = ginvcdf[blockDim.x * idx1d + idx1dold];
            }
        }

        __threadfence_block();
    }

    /**
     *  Load use-defined launch angle function (inversion of CDF) to the shared memory (second gcfg->nangle floats)
     */
    if (gcfg->nangle) {
        idx1d = gcfg->nangle / blockDim.x;

        for (idx1dold = 0; idx1dold < idx1d; idx1dold++) {
            ppath[threadIdx.x * idx1d + idx1dold + gcfg->nphaselen] = gangleinvcdf[threadIdx.x * idx1d + idx1dold];
        }

        if (gcfg->nangle - (idx1d * blockDim.x) > 0 && threadIdx.x == 0) {
            for (idx1dold = 0; idx1dold < gcfg->nangle - (idx1d * blockDim.x) ; idx1dold++) {
                ppath[blockDim.x * idx1d + idx1dold + gcfg->nphaselen] = gangleinvcdf[blockDim.x * idx1d + idx1dold];
            }
        }

        __threadfence_block();
    }

    /** Threads beyond the static photon split have nothing to do. With dynamic dispatch every thread
     *  must instead reach the barrier below and draw from the block counter. */
    if (!gcfg->dynload && idx >= gcfg->threadphoton * (blockDim.x * gridDim.x) + gcfg->oddphotons) {
        return;
    }

    if (gcfg->dynload) {
        if (threadIdx.x == 0) {
            gblockphoton = gcfg->blockphoton + ((int)blockIdx.x < gcfg->blockextra);
        }

        __syncthreads();
    }

    ppath = (float*)(sharedmem + sizeof(float) * (gcfg->nphaselen + gcfg->nanglelen) + blockDim.x * (gcfg->issaveseed * RAND_BUF_LEN * sizeof(RandType)));
    len = gcfg->w0offset + gcfg->srcnum + ((gcfg->outputtype == otRF || gcfg->outputtype == otRFmus) << 1);
    ppath += threadIdx.x * (int)len; // block#2: maxmedia*thread number to store the partial
    clearpath(ppath, (int)len);
    ppath[gcfg->partialdata]  = genergy[idx << 1];
    ppath[gcfg->partialdata + 1] = genergy[(idx << 1) + 1];

    *((float4*)(&prop)) = gproperty[1];

    /**
     * Initialize RNG states
     */

    gpu_rng_init(t, n_seed, idx);

    /**
     * Launch the first photon
     */

    if (launchnewphoton<ispencil, isreflect, islabel, issvmc, ispolarized, isrfforward>(&p, &v, &s, &f, &rv, flipdir, &prop, &idx1d, field, &mediaid, &w0, 0, ppath,
            n_det, detectedphoton, t, (RandType*)(sharedmem + sizeof(float) * (gcfg->nphaselen + gcfg->nanglelen) + threadIdx.x * gcfg->issaveseed * RAND_BUF_LEN * sizeof(RandType)), media, srcpattern,
            idx, (RandType*)n_seed, seeddata, gdebugdata, gprogress, photontof, &nuvox)) {
        GPUDEBUG(("thread %d: fail to launch photon\n", idx));
        n_pos[idx] = *((float4*)(&p));
        n_dir[idx] = *((float4*)(&v));
        n_len[idx] = *((float4*)(&f));
        return;
    }

    /**
     * The following lines initialize photon state variables, RNG states and
     */
    rv = float3(__fdividef(1.f, v.x), __fdividef(1.f, v.y), __fdividef(1.f, v.z));

    if (isrfforward) {
        w_re = w0_re = p.w;
        w_im = w0_im = 0.f;
    }

    isdet = mediaid & DET_MASK;
    mediaid &= MED_MASK; // keep isdet to 0 to avoid launching photon ina

    /**
     *   @brief The main photon movement loop
     *   Each pass of this loop, we advance photon by one step - meaning that it is either
     *   moved from one voxel to the immediately next voxel when the scattering path continues,
     *   or moved to the end of the scattering path if it ends within the current voxel.
     */

    while (gcfg->dynload || f.ndone < (gcfg->threadphoton + (idx < gcfg->oddphotons))) {

        GPUDEBUG(("photonid [%d] L=%f w=%e medium=%d\n", (int)f.ndone, f.pscat, p.w, mediaid));

        /**
         *   @brief A scattering event
         *   When a photon arrives at a scattering site, 3 values are regenrated
         *   1 - a random unitless scattering length f.pscat,
         *   2 - a 0-2pi uniformly random arimuthal angle
         *   3 - a 0-pi random zenith angle based on the Henyey-Greenstein Phase Function
         */
        if (f.pscat <= 0.f) { //< if this photon has finished his current scattering path, calculate next scat length & angles
            f.pscat = rand_next_scatlen(t); //< random scattering probability, unit-less, exponential distribution

            GPUDEBUG(("scat L=%f RNG=[%0lX %0lX] \n", f.pscat, t[0], t[1]));

            if (v.nscat != EPS) { //< if v.nscat is EPS, this means it is the initial launch direction, no need to change direction
                //< random arimuthal angle
                float cphi = 1.f, sphi = 0.f, theta, stheta, ctheta;
                float tmp0 = 0.f;

                if (ispolarized && !gcfg->is2d) {
                    uint i = (uint)NANGLES * ((mediaid & MED_MASK) - 1);

                    /** Rejection method to choose azimuthal angle phi and deflection angle theta */
                    float I0, I, sin2phi, cos2phi;

                    do {
                        theta = acosf(2.f * rand_next_zangle(t) - 1.f);
                        tmp0 = TWO_PI * rand_next_aangle(t);
                        sincosf(2.f * tmp0, &sin2phi, &cos2phi);
                        I0 = gsmatrix[i].x * s.i + gsmatrix[i].y * (s.q * cos2phi + s.u * sin2phi);
                        uint ithedeg = floorf(theta * NANGLES * (R_PI - EPS));
                        I = gsmatrix[i + ithedeg].x * s.i + gsmatrix[i + ithedeg].y * (s.q * cos2phi + s.u * sin2phi);
                    } while (rand_uniform01(t)*I0 >= I);

                    sincosf(tmp0, &sphi, &cphi);
                    sincosf(theta, &stheta, &ctheta);

                    GPUDEBUG(("scat phi=%f\n", tmp0));
                    GPUDEBUG(("scat theta=%f\n", theta));
                } else {
                    if (!gcfg->is2d) {
                        tmp0 = TWO_PI * rand_next_aangle(t); //next arimuth angle
                        sincosf(tmp0, &sphi, &cphi);
                    }

                    GPUDEBUG(("scat phi=%f\n", tmp0));

                    if (gcfg->nphase > 2) { // after padding the left/right ends, nphase must be 3 or more
                        tmp0 = rand_uniform01(t) * (gcfg->nphase - 1);
                        theta = tmp0 - ((int)tmp0);
                        tmp0 = (1.f - theta) * ((float*)(sharedmem))[(int)tmp0   >= gcfg->nphase ? gcfg->nphase - 1 : (int)(tmp0)  ] +
                               theta * ((float*)(sharedmem))[(int)tmp0 + 1 >= gcfg->nphase ? gcfg->nphase - 1 : (int)(tmp0) + 1];
                        theta = acosf(tmp0);
                        stheta = sinf(theta);
                        ctheta = tmp0;
                    } else {
                        tmp0 = (v.nscat > gcfg->gscatter) ? 0.f : prop.g;

                        /** Here we use Henyey-Greenstein Phase Function, "Handbook of Optical Biomedical Diagnostics",2002,Chap3,p234, also see Boas2002 */
                        if (fabsf(tmp0) > EPS) { //< if prop.g is too small, the distribution of theta is bad
                            tmp0 = (1.f - prop.g * prop.g) / (1.f - prop.g + 2.f * prop.g * rand_next_zangle(t));
                            tmp0 *= tmp0;
                            tmp0 = (1.f + prop.g * prop.g - tmp0) / (2.f * prop.g);

                            // in early CUDA, when ran=1, CUDA gives 1.000002 for tmp0 which produces nan later
                            // detected by Ocelot,thanks to Greg Diamos,see http://bit.ly/cR2NMP
                            tmp0 = fmaxf(-1.f, fminf(1.f, tmp0));

                            theta = acosf(tmp0);
                            stheta = sinf(theta);
                            ctheta = tmp0;
                        } else {
                            theta = acosf(2.f * rand_next_zangle(t) - 1.f);
                            sincosf(theta, &stheta, &ctheta);
                        }
                    }

                    GPUDEBUG(("scat theta=%f\n", theta));
                }

#ifdef SAVE_DETECTORS

                if (gcfg->savedet) {
                    if (SAVE_NSCAT(gcfg->savedetflag)) {
                        if (issvmc) { //< SVMC mode
                            if (SV_CURLABEL(nuvox.sv) > 0) {
                                ((uint*)ppath)[SV_CURLABEL(nuvox.sv) - 1]++;
                            }
                        } else {
                            ((uint*)ppath)[mcx_detlabel(mediaid) - 1]++;
                        }
                    }

                    /** accummulate momentum transfer */
                    if (SAVE_MOM(gcfg->savedetflag)) {
                        if (issvmc) { //< SVMC mode
                            if (SV_CURLABEL(nuvox.sv) > 0)
                                ppath[gcfg->maxmedia * (SAVE_NSCAT(gcfg->savedetflag) + SAVE_PPATH(gcfg->savedetflag)) +
                                                     SV_CURLABEL(nuvox.sv) - 1] += 1.f - ctheta;
                        } else
                            ppath[gcfg->maxmedia * (SAVE_NSCAT(gcfg->savedetflag) + SAVE_PPATH(gcfg->savedetflag)) +
                                                 mcx_detlabel(mediaid) - 1] += 1.f - ctheta;
                    }
                }

#endif

                /** Store old direction cosines for polarized photon simulation */
                if (ispolarized) {
                    rv = float3(v.x, v.y, v.z);
                }

                /** Update direction vector with the two random angles */
                if (gcfg->is2d) {
                    rotatevector2d(&v, (rand_next_aangle(t) > 0.5f ? stheta : -stheta), ctheta);
                } else {
                    rotatevector(&v, stheta, ctheta, sphi, cphi);
                }

                v.nscat++;

                /** Update stokes parameters */
                if (ispolarized) {
                    updatestokes(&s, theta, tmp0, (float3*)&rv, (float3*)&v, &mediaid, gsmatrix);
                }

                /** Only compute the reciprocal vector when v is changed, this saves division calculations, which are very expensive on the GPU */
                rv = float3(__fdividef(1.f, v.x), __fdividef(1.f, v.y), __fdividef(1.f, v.z));

                if (gcfg->outputtype == otWP || gcfg->outputtype == otDCS || gcfg->outputtype == otWPTOF || (gcfg->seed == SEED_FROM_FILE && gcfg->outputtype == otRFmus)) {
                    //< photontof[] and replayweight[] should be cached using local mem to avoid global read
                    int photonidx = idx * gcfg->threadphoton + min(idx, gcfg->oddphotons - 1) + (int)f.ndone;
                    int tshift = MIN(gcfg->maxgate - 1, (int)(floorf((photontof[photonidx] - gcfg->twin0) * gcfg->Rtstep)));
                    tshift += (gcfg->replaydet == -1) ? (((photondetid[photonidx] & 0xFFFF) - 1) * gcfg->maxgate) : 0;

                    if (gcfg->extrasrclen && gcfg->srcid < 0) {
                        tshift += ((int)ppath[gcfg->w0offset - 1] - 1) * ((gcfg->replaydet == -1) ? gcfg->detnum : 1) * gcfg->maxgate;
                    }

                    theta = replayweight[photonidx];

                    /** in SVMC, a voxel may contain two media, thus the mus at the scattering site is only
                        known inside the kernel and must be divided here; \c gproperty stores mus in voxel
                        unit (pre-scaled by unitinmm in mcx_prep), so the resulting 1/mus is converted back
                        to mm by the single \c cfg->unitinmm factor applied in the normalization step below */
                    if (issvmc && (gcfg->outputtype == otRFmus || gcfg->outputtype == otWP || gcfg->outputtype == otWPTOF)) {
                        theta = (prop.mus == 0.f) ? 0.f : __fdividef(theta, prop.mus);
                    }

                    if (gcfg->outputtype == otRFmus) {
                        ctheta = ppath[gcfg->w0offset + gcfg->srcnum];
                        stheta = ppath[gcfg->w0offset + gcfg->srcnum + 1];

                        tmp0 = theta * ctheta;
                        sphi = theta * stheta;
                    } else if (gcfg->outputtype == otWP) {
                        tmp0 = theta;
                    } else {
                        tmp0 = (gcfg->outputtype == otDCS) ? (1.f - ctheta) : 1.f;
                        tmp0 = (gcfg->outputtype == otWPTOF) ? photontof[photonidx] * 1e9f : tmp0;
                        tmp0 *= theta;
                    }

                    /** with a pattern/pattern3d source, photon sharing gives every pattern an interleaved
                        slot in the field and each deposit must carry that pattern's launch weight, the same
                        way the propagation-step deposit below handles srcnum>1 */
                    int ispattern = (gcfg->srctype == MCX_SRC_PATTERN || gcfg->srctype == MCX_SRC_PATTERN3D);

                    for (int isrc = 0; isrc < (ispattern ? gcfg->srcnum : 1); isrc++) {
                        float wsrc = 1.f;
                        uint64_t fieldid = idx1d + tshift * gcfg->dimlen.z;

                        if (ispattern) {
                            if (fabsf(ppath[gcfg->w0offset + isrc]) == 0.f) {
                                continue;
                            }

                            wsrc = (gcfg->srcnum == 1) ? 1.f : ppath[gcfg->w0offset + isrc];
                            fieldid = fieldid * gcfg->srcnum + isrc;
                        }

#ifdef USE_DOUBLE
                        atomicAdd(& field[fieldid], tmp0 * wsrc);

                        if (gcfg->outputtype == otRFmus) {
                            atomicAdd(& field[fieldid + (uint64_t)gcfg->dimlen.z * gcfg->dimlen.w * 2], sphi * wsrc);
                        }

#elif defined(USE_FIXEDPOINT)
                        mcx_accum(field, fieldid, 0, tmp0 * wsrc);

                        if (gcfg->outputtype == otRFmus) {
                            mcx_accum(field, fieldid, 1, sphi * wsrc);
                        }

#else
                        /** apply double-buffer to prevent float round-off when voxel count exceeds 2^24 */
                        float oldval_wp = atomicadd(& field[fieldid], tmp0 * wsrc);

                        if (fabsf(oldval_wp) > MAX_ACCUM) {
                            atomicadd(& field[fieldid], ((oldval_wp > 0.f) ? -MAX_ACCUM : MAX_ACCUM));
                            atomicadd(& field[fieldid + (uint64_t)gcfg->dimlen.z * gcfg->dimlen.w], ((oldval_wp > 0.f) ? MAX_ACCUM : -MAX_ACCUM));
                        }

                        if (gcfg->outputtype == otRFmus) {
                            /** rfmus: imaginary in 3rd quarter [2F..3F), double-buffer in 4th quarter [3F..4F) */
                            float oldval_im = atomicadd(& field[fieldid + (uint64_t)gcfg->dimlen.z * gcfg->dimlen.w * 2], sphi * wsrc);

                            if (fabsf(oldval_im) > MAX_ACCUM) {
                                atomicadd(& field[fieldid + (uint64_t)gcfg->dimlen.z * gcfg->dimlen.w * 2], ((oldval_im > 0.f) ? -MAX_ACCUM : MAX_ACCUM));
                                atomicadd(& field[fieldid + (uint64_t)gcfg->dimlen.z * gcfg->dimlen.w * 3], ((oldval_im > 0.f) ? MAX_ACCUM : -MAX_ACCUM));
                            }
                        }

#endif
                        GPUDEBUG(("atomic write to [%d] %e, w=%f\n", idx1d, tmp0, p.w));
                    }
                }

                if (gcfg->debuglevel & (MCX_DEBUG_MOVE | MCX_DEBUG_MOVE_ONLY)) {
                    if (ispolarized && gcfg->istrajstokes) {
                        savedebugstokes(&p, &s, MCX_TRAJ_ID(f.ndone, idx), gdebugdata, (int)ppath[gcfg->w0offset - 1]);
                    } else {
                        savedebugdata(&p, MCX_TRAJ_ID(f.ndone, idx), gdebugdata, (int)ppath[gcfg->w0offset - 1]);
                    }
                }
            }

            v.nscat = (int)v.nscat;

            if (issvmc) {
                testint = 1;    //< new propagation direction after scattering, enable ray-interface intersection test
            }
        }

        /** Read the optical property of the current voxel */
        n1 = prop.n;

        if (islabel) {
            *((float4*)(&prop)) = gproperty[mediaid & MED_MASK];
        } else if (issvmc) {
            if (!SV_ISSPLIT(nuvox.sv)) {
                updateproperty<islabel, issvmc>(&prop, mediaid, t, idx1d, media, (float3*)&p, &nuvox, flipdir);
            }
        } else {
            updateproperty<islabel, issvmc>(&prop, mediaid, t, idx1d, media, (float3*)&p, &nuvox, flipdir);
        }

        /** Advance photon 1 step to the next voxel */
        len = hitgrid((float3*)&p, (float3*)&v, &rv.x, flipdir); // propagate the photon to the first intersection to the grid

        /** the scattering coefficient in effect: mus, or mus*(1-g) once the photon has
            scattered gscatter times -- 0 for g=1 then, as for mus=0, and a photon
            that does not scatter just moves to the next voxel */
        float musp = prop.mus * (v.nscat + 1.f > gcfg->gscatter ? (1.f - prop.g) : 1.f);

        /** convert photon movement length to unitless scattering length by multiplying with mus */
        float slen = len * musp; //unitless (minstep=grid, mus=1/grid)

        GPUDEBUG(("p=[%f %f %f] -> <%f %f %f>*%f -> hit=[%d %d %d] flip=%d\n", p.x, p.y, p.z, v.x, v.y, v.z, len, flipdir[0], flipdir[1], flipdir[2], flipdir[3]));

        /** if the consumed unitless scat length is less than what's left in f.pscat, keep moving; otherwise, stop in this voxel */
        slen = fminf(slen, f.pscat);

        /** final length that the photon moves - either the length to move to the next voxel, or the remaining scattering length */
        len = ((musp == 0.f) ? len : (slen / musp));

        /** perform ray-interface intersection test to consider intra-voxel curvature (SVMC mode) */
        if (issvmc) {
            if (SV_ISSPLIT(nuvox.sv) && testint) {
                hitintf = ray_plane_intersect((float3*)&p, &v, &prop, len, slen, &nuvox);
            } else {
                hitintf = 0;
            }
        }

        /** if photon moves to the next voxel, use the precomputed intersection coord */
        *((float3*)(&p)) = float3(p.x + len * v.x, p.y + len * v.y, p.z + len * v.z);

        /** although the below 3 lines look dumb, if you change it to flipdir[flipdir[3]] += ..., the speed drops by half, likely due to step locking */
        if (flipdir[3] == 0) {
            flipdir[0] += (slen == f.pscat || (issvmc && hitintf)) ? 0 : (v.x > 0.f ? 1 : -1);
        }

        if (flipdir[3] == 1) {
            flipdir[1] += (slen == f.pscat || (issvmc && hitintf)) ? 0 : (v.y > 0.f ? 1 : -1);
        }

        if (flipdir[3] == 2) {
            flipdir[2] += (slen == f.pscat || (issvmc && hitintf)) ? 0 : (v.z > 0.f ? 1 : -1);
        }

        /** calculate photon energy loss */
        if (isrfforward) {
            /* Eq.9: w <- w * exp[-(mua + i*omega*n/c0) * ds]
             * exp(-(a+ib)) = exp(-a)*(cos(b) - i*sin(b)) */
            float rf_atten = expf(-prop.mua * len);
            float rf_cos, rf_sin;
            sincosf(gcfg->omega * prop.n * gcfg->oneoverc0 * len, &rf_sin, &rf_cos);
            float tmp = w_re;
            w_re = rf_atten * ( tmp  * rf_cos + w_im * rf_sin);
            w_im = rf_atten * (-tmp  * rf_sin + w_im * rf_cos);
            p.w = sqrtf(w_re * w_re + w_im * w_im); /**< magnitude for Russian roulette threshold */
        } else {
#ifdef USE_MORE_DOUBLE
            p.w *= exp(-(OutputType)prop.mua * len);
#else
            p.w *= expf(-prop.mua * len);
#endif
        }

        /** remaining unitless scattering length: sum(s_i*mus_i), unit-less */
        f.pscat -= slen;

        /** update photon timer to add time-of-flight (unit = s) */
        f.t += len * prop.n * gcfg->oneoverc0;
        f.pathlen += len;

        GPUDEBUG(("update p=[%f %f %f] -> len=%f\n", p.x, p.y, p.z, len));

#ifdef SAVE_DETECTORS

        /** accummulate partial path of the current medium */
        if (gcfg->savedet) {
            if (SAVE_PPATH(gcfg->savedetflag)) {
                if (issvmc) {
                    if (SV_CURLABEL(nuvox.sv) > 0) {
                        ppath[gcfg->maxmedia * (SAVE_NSCAT(gcfg->savedetflag)) + SV_CURLABEL(nuvox.sv) - 1] += len;    //(unit=grid)
                    }
                } else {
                    ppath[gcfg->maxmedia * (SAVE_NSCAT(gcfg->savedetflag)) + mcx_detlabel(mediaid) - 1] += len; //(unit=grid)
                }
            }
        }

#endif

        mediaidold = mediaid | (isdet & DET_MASK);
        idx1dold = idx1d;
        idx1d = (flipdir[2] * gcfg->dimlen.y + flipdir[1] * gcfg->dimlen.x + flipdir[0]);
        GPUDEBUG(("idx1d [%d]->[%d] [%d %d %d %d]\n", idx1dold, idx1d, flipdir[0], flipdir[1], flipdir[2], flipdir[3]));

        /** read the medium index of the new voxel (current or next) */
        if ((ushort)flipdir[0] >= gcfg->maxidx.x || (ushort)flipdir[1] >= gcfg->maxidx.y || (ushort)flipdir[2] >= gcfg->maxidx.z) {
            /** if photon moves outside of the volume, set mediaid to 0 */
            mediaid = 0;
            idx1d = (flipdir[0] < 0 || flipdir[1] < 0 || flipdir[2] < 0) ? OUTSIDE_VOLUME_MIN : OUTSIDE_VOLUME_MAX;
            isdet = gcfg->bc[(idx1d == OUTSIDE_VOLUME_MAX) * 3 + flipdir[3]]; /** isdet now stores the boundary condition flag, this will be overwriten before the end of the loop */
            GPUDEBUG(("moving outside: [%f %f %f], idx1d [%d]->[out], bcflag %d\n", p.x, p.y, p.z, idx1d, isdet));
        } else {
            /** otherwise, read the optical property index */
            mediaid = mcx_media_load(media, idx1d);
            isdet = mediaid & DET_MASK; /** upper 16bit is the mask of the covered detector */
            mediaid &= MED_MASK;       /** lower 16bit is the medium index */
        }

        GPUDEBUG(("medium [%d]->[%d]\n", mediaidold, mediaid));

        /**  save fluence to the voxel when photon moves out */
        if ((idx1d != idx1dold || (issvmc && hitintf)) && mediaidold) {

            /**  if t is within the time window, which spans cfg->maxgate*cfg->tstep.wide */
            if (gcfg->save2pt && f.t >= gcfg->twin0 && f.t < gcfg->twin1) {
#ifdef USE_MORE_DOUBLE
                OutputType weight = ZERO;
#else
                float weight = 0.f;
#endif
                float weight_im = 0.f; /**< imaginary fluence deposit for RF forward, computed alongside weight */
                int tshift = MIN(gcfg->maxgate - 1, (int)(floorf((f.t - gcfg->twin0) * gcfg->Rtstep)));

                /** calculate the quality to be accummulated */
                if (isrfforward) {
                    /** RF forward: deposit = (w0-w) / (mua + i*omega*n/c0), real and imag parts */
                    float dw_re_rf = w0_re - w_re;
                    float dw_im_rf = w0_im - w_im;
                    float a_im_rf = gcfg->omega * prop.n * gcfg->oneoverc0;
                    float a_mag2_rf = prop.mua * prop.mua + a_im_rf * a_im_rf;
                    weight    = (a_mag2_rf < EPS) ? (w0_re * f.pathlen) :
                                __fdividef(dw_re_rf * prop.mua + dw_im_rf * a_im_rf, a_mag2_rf);
                    weight_im = (a_mag2_rf < EPS) ? (w0_im * f.pathlen) :
                                __fdividef(dw_im_rf * prop.mua - dw_re_rf * a_im_rf, a_mag2_rf);
                } else if (gcfg->outputtype == otEnergy) {
                    weight = w0 - p.w;
                } else if (gcfg->outputtype == otFluence || gcfg->outputtype == otFlux || MCX_IS_ADJOINT_TYPE(gcfg->outputtype)) {
                    weight = (prop.mua < EPS) ? (w0 * f.pathlen) : __fdividef(w0 - p.w, prop.mua);   /** when mua->0, the first two terms of Taylor expansion of w0*(1-exp(-mua*len))/mua = w0*len - mua*len^2*w0/2 */
                } else if (gcfg->seed == SEED_FROM_FILE) {
                    if (gcfg->outputtype == otJacobian || gcfg->outputtype == otRF || gcfg->outputtype == otWLTOF) {
                        weight = replayweight[(idx * gcfg->threadphoton + min(idx, gcfg->oddphotons - 1) + (int)f.ndone)] * f.pathlen;

                        if (gcfg->outputtype == otRF) {
                            weight = -weight * ppath[gcfg->w0offset + gcfg->srcnum];
                        } else if (gcfg->outputtype == otWLTOF) {
                            weight = weight * photontof[idx * gcfg->threadphoton + min(idx, gcfg->oddphotons - 1) + (int)f.ndone] * 1e9f;
                        }

                        tshift = (idx * gcfg->threadphoton + min(idx, gcfg->oddphotons - 1) + (int)f.ndone);
                        tshift = (int)(floorf((photontof[tshift] - gcfg->twin0) * gcfg->Rtstep)) +
                                 ( (gcfg->replaydet == -1) ? (((photondetid[tshift] & 0xFFFF) - 1) * gcfg->maxgate) : 0);
                    }
                } else if (gcfg->outputtype == otL) {
                    weight = w0 * f.pathlen;
                }

                if (gcfg->extrasrclen && gcfg->srcid < 0) {
                    tshift += ((int)ppath[gcfg->w0offset - 1] - 1) * ((gcfg->replaydet == -1) ? gcfg->detnum : 1) * gcfg->maxgate;
                }

                GPUDEBUG(("deposit to [%d] %e, w=%f\n", idx1dold, weight, p.w));

                if (fabsf(weight) > 0.f || gcfg->outputtype == otRF) {
                    if (gcfg->srctype != MCX_SRC_PATTERN && gcfg->srctype != MCX_SRC_PATTERN3D) {
#ifdef USE_DOUBLE
                        atomicAdd(& field[idx1dold + tshift * gcfg->dimlen.z], weight);
#elif defined(USE_FIXEDPOINT)
                        mcx_accum(field, idx1dold + tshift * gcfg->dimlen.z, 0, weight);

                        if (isrfforward) {
                            mcx_accum(field, idx1dold + tshift * gcfg->dimlen.z, 1, weight_im);
                        } else if (gcfg->outputtype == otRF && gcfg->omega > 0.f) {
                            mcx_accum(field, idx1dold + tshift * gcfg->dimlen.z, 1, -replayweight[(idx * gcfg->threadphoton + min(idx, gcfg->oddphotons - 1) + (int)f.ndone)] * f.pathlen * ppath[gcfg->w0offset + gcfg->srcnum + 1]);
                        }

#else
                        float oldval = atomicadd(& field[idx1dold + tshift * gcfg->dimlen.z], weight);

                        GPUDEBUG(("atomic writing to [%d] %e, oldval=%f\n", idx1dold, weight, oldval));

                        if (fabsf(oldval) > MAX_ACCUM && (gcfg->outputtype != otRF || isrfforward)) {
                            atomicadd(& field[idx1dold + tshift * gcfg->dimlen.z], ((oldval > 0.f) ? -MAX_ACCUM : MAX_ACCUM));
                            atomicadd(& field[idx1dold + tshift * gcfg->dimlen.z + (uint64_t)gcfg->dimlen.z * gcfg->dimlen.w], ((oldval > 0.f) ? MAX_ACCUM : -MAX_ACCUM));
                            GPUDEBUG(("reducing float round-off error by moving %e to [%d], oldval=%f\n", MAX_ACCUM, idx1dold + tshift * gcfg->dimlen.z + (uint64_t)gcfg->dimlen.z * gcfg->dimlen.w, oldval));
                        } else if (isrfforward || (gcfg->outputtype == otRF && gcfg->omega > 0.f)) {
                            if (isrfforward) {
                                /** RF forward: deposit Im to 3rd quarter [2F..3F), with double-buf in 4th quarter [3F..4F) */
                                float oldval_im = atomicadd(& field[idx1dold + tshift * gcfg->dimlen.z + (uint64_t)gcfg->dimlen.z * gcfg->dimlen.w * 2], weight_im);

                                if (fabsf(oldval_im) > MAX_ACCUM) {
                                    atomicadd(& field[idx1dold + tshift * gcfg->dimlen.z + (uint64_t)gcfg->dimlen.z * gcfg->dimlen.w * 2], ((oldval_im > 0.f) ? -MAX_ACCUM : MAX_ACCUM));
                                    atomicadd(& field[idx1dold + tshift * gcfg->dimlen.z + (uint64_t)gcfg->dimlen.z * gcfg->dimlen.w * 3], ((oldval_im > 0.f) ? MAX_ACCUM : -MAX_ACCUM));
                                }
                            } else {
                                oldval = -replayweight[(idx * gcfg->threadphoton + min(idx, gcfg->oddphotons - 1) + (int)f.ndone)] * f.pathlen * ppath[gcfg->w0offset + gcfg->srcnum + 1];
                                atomicadd(& field[idx1dold + tshift * gcfg->dimlen.z + (uint64_t)gcfg->dimlen.z * gcfg->dimlen.w], oldval);
                            }
                        }

#endif
                    } else {
                        for (int i = 0; i < gcfg->srcnum; i++) {
                            if (fabs(ppath[gcfg->w0offset + i]) > 0.f) {
#ifdef USE_DOUBLE
                                atomicAdd(& field[(idx1dold + tshift * gcfg->dimlen.z)*gcfg->srcnum + i], (gcfg->srcnum == 1 ? weight : weight * ppath[gcfg->w0offset + i]));
#elif defined(USE_FIXEDPOINT)
                                float pw = (gcfg->srcnum == 1) ? 1.f : ppath[gcfg->w0offset + i];
                                mcx_accum(field, (idx1dold + tshift * gcfg->dimlen.z) * gcfg->srcnum + i, 0, weight * pw);

                                if (isrfforward) {
                                    mcx_accum(field, (idx1dold + tshift * gcfg->dimlen.z) * gcfg->srcnum + i, 1, weight_im * pw);
                                } else if (gcfg->outputtype == otRF) {
                                    mcx_accum(field, (idx1dold + tshift * gcfg->dimlen.z) * gcfg->srcnum + i, 1, -replayweight[(idx * gcfg->threadphoton + min(idx, gcfg->oddphotons - 1) + (int)f.ndone)] * f.pathlen * ppath[gcfg->w0offset + gcfg->srcnum + 1] * pw);
                                }

#else
                                float oldval = atomicadd(& field[(idx1dold + tshift * gcfg->dimlen.z) * gcfg->srcnum + i], (gcfg->srcnum == 1 ? weight : weight * ppath[gcfg->w0offset + i]));

                                if (fabsf(oldval) > MAX_ACCUM && (gcfg->outputtype != otRF || isrfforward)) {
                                    atomicadd(& field[(idx1dold + tshift * gcfg->dimlen.z)*gcfg->srcnum + i], ((oldval > 0.f) ? -MAX_ACCUM : MAX_ACCUM));
                                    atomicadd(& field[(idx1dold + tshift * gcfg->dimlen.z)*gcfg->srcnum + i + (uint64_t)gcfg->dimlen.z * gcfg->dimlen.w], ((oldval > 0.f) ? MAX_ACCUM : -MAX_ACCUM));
                                } else if (isrfforward) {
                                    float ov_im_pp = atomicadd(& field[(idx1dold + tshift * gcfg->dimlen.z) * gcfg->srcnum + i + (uint64_t)gcfg->dimlen.z * gcfg->dimlen.w * 2], (gcfg->srcnum == 1 ? weight_im : weight_im * ppath[gcfg->w0offset + i]));

                                    if (fabsf(ov_im_pp) > MAX_ACCUM) {
                                        atomicadd(& field[(idx1dold + tshift * gcfg->dimlen.z)*gcfg->srcnum + i + (uint64_t)gcfg->dimlen.z * gcfg->dimlen.w * 2], ((ov_im_pp > 0.f) ? -MAX_ACCUM : MAX_ACCUM));
                                        atomicadd(& field[(idx1dold + tshift * gcfg->dimlen.z)*gcfg->srcnum + i + (uint64_t)gcfg->dimlen.z * gcfg->dimlen.w * 3], ((ov_im_pp > 0.f) ? MAX_ACCUM : -MAX_ACCUM));
                                    }
                                } else if (gcfg->outputtype == otRF) {
                                    /** the sine-weighted (imaginary) part must carry the same per-pattern
                                        weight ppath[w0offset+i] as the cosine-weighted part deposited above */
                                    oldval = -replayweight[(idx * gcfg->threadphoton + min(idx, gcfg->oddphotons - 1) + (int)f.ndone)] * f.pathlen * ppath[gcfg->w0offset + gcfg->srcnum + 1];
                                    atomicadd(& field[(idx1dold + tshift * gcfg->dimlen.z)*gcfg->srcnum + i + (uint64_t)gcfg->dimlen.z * gcfg->dimlen.w], (gcfg->srcnum == 1 ? oldval : oldval * ppath[gcfg->w0offset + i]));
                                }

#endif
                            }
                        }
                    }

                    GPUDEBUG(("atomic write to [%d] %e, w=%f\n", idx1dold, weight, p.w));
                }
            }

            w0 = p.w;

            if (isrfforward) {
                w0_re = w_re;
                w0_im = w_im;
            }

            f.pathlen = 0.f;
        } else {
            mediaid = mediaidold;
        }

        /** in SVMC mode, update tissue type when photons cross voxel or intra-voxel boundary */
        if (issvmc) {
            if (idx1d != idx1dold) {
                updateproperty<islabel, issvmc>(&prop, mediaid, t, idx1d, media, (float3*)&p, &nuvox, flipdir);
                testint = 1; // re-enable ray-interface intesection test after launching a new photon under SVMC mode
            } else if (hitintf) {
                nuvox.nv = -nuvox.nv; // flip normal vector for transmission
                nuvox.pd = -nuvox.pd; // keep pd consistent with flipped nv
                SV_FLIP_ISUPPER(nuvox.sv);
                testint = 0; // disable ray-interafece intersection test immediately after an intersection event
            }
        }

        /** launch new photon when exceed time window or moving from non-zero voxel to zero voxel without reflection */
        if ((mediaid == 0 && ((!isreflect || (isreflect && n1 == gproperty[0].w)) || (((isdet & 0xF) == bcUnknown && !gcfg->doreflect)
                              || (isdet & 0xF) == bcAbsorb || (isdet & 0xF) == bcCyclic)) && (isdet & 0xF) != bcMirror) ||
                (issvmc && (idx1d != idx1dold || hitintf) && !SV_ISUPPER(nuvox.sv) && !SV_LOWER(nuvox.sv) && (!isreflect || (isreflect && n1 == gproperty[0].w))) ||
                f.t > gcfg->twin1) {
            if (isdet == bcCyclic) {
                if (flipdir[3] == 0) {
                    p.x = mcx_nextafterf(roundf(p.x + ((idx1d == OUTSIDE_VOLUME_MIN) ? gcfg->maxidx.x : -gcfg->maxidx.x)), (v.x > 0.f) - (v.x < 0.f));
                    flipdir[0] = floorf(p.x);
                }

                if (flipdir[3] == 1) {
                    p.y = mcx_nextafterf(roundf(p.y + ((idx1d == OUTSIDE_VOLUME_MIN) ? gcfg->maxidx.y : -gcfg->maxidx.y)), (v.y > 0.f) - (v.y < 0.f));
                    flipdir[1] = floorf(p.y);
                }

                if (flipdir[3] == 2) {
                    p.z = mcx_nextafterf(roundf(p.z + ((idx1d == OUTSIDE_VOLUME_MIN) ? gcfg->maxidx.z : -gcfg->maxidx.z)), (v.z > 0.f) - (v.z < 0.f));
                    flipdir[2] = floorf(p.z);
                }

                if ((ushort)flipdir[0] < gcfg->maxidx.x && (ushort)flipdir[1] < gcfg->maxidx.y && (ushort)flipdir[2] < gcfg->maxidx.z) {
                    idx1d = (flipdir[2] * gcfg->dimlen.y + flipdir[1] * gcfg->dimlen.x + flipdir[0]);
                    mediaid = mcx_media_load(media, idx1d);
                    isdet = mediaid & DET_MASK; /** upper 16bit is the mask of the covered detector */
                    mediaid &= MED_MASK;       /** lower 16bit is the medium index */
                    GPUDEBUG(("Cyclic boundary condition, moving photon in dir %d at %d flag, new pos=[%f %f %f] [%d %d %d]\n", flipdir[3], isdet, p.x, p.y, p.z, flipdir[0], flipdir[1], flipdir[2]));
                    continue;
                }
            }

            GPUDEBUG(("direct relaunch at idx=[%d] mediaid=[%d], ref=[%d] bcflag=%d timegate=%d\n", idx1d, mediaid, gcfg->doreflect, isdet, f.t > gcfg->twin1));

            if (launchnewphoton<ispencil, isreflect, islabel, issvmc, ispolarized, isrfforward>(&p, &v, &s, &f, &rv, flipdir, &prop, &idx1d, field, &mediaid, &w0,
                    (((idx1d == OUTSIDE_VOLUME_MAX && gcfg->bc[9 + flipdir[3]]) || (idx1d == OUTSIDE_VOLUME_MIN && gcfg->bc[6 + flipdir[3]])) ? OUTSIDE_VOLUME_MIN : (mediaidold & DET_MASK)),
                    ppath, n_det, detectedphoton, t, (RandType*)(sharedmem + sizeof(float) * (gcfg->nphaselen + gcfg->nanglelen) + threadIdx.x * gcfg->issaveseed * RAND_BUF_LEN * sizeof(RandType)),
                    media, srcpattern, idx, (RandType*)n_seed, seeddata, gdebugdata, gprogress, photontof, &nuvox)) {
                break;
            }

            isdet = mediaid & DET_MASK;
            mediaid &= MED_MASK;

            if (isrfforward) {
                w_re = w0_re = p.w;
                w_im = w0_im = 0.f;
            }

            if (issvmc) {
                testint = 1;    // re-enable ray-interface intesection test after launching a new photon under SVMC mode
            }

            continue;
        }

        /** perform Russian Roulette*/
        if (fabsf(p.w) < gcfg->minenergy) {
            if (rand_do_roulette(t)*ROULETTE_SIZE <= 1.f) {
                p.w *= ROULETTE_SIZE;

                if (isrfforward) {
                    w_re *= ROULETTE_SIZE;
                    w_im *= ROULETTE_SIZE;
                    w0_re *= ROULETTE_SIZE;
                    w0_im *= ROULETTE_SIZE;
                }
            } else {
                GPUDEBUG(("relaunch after Russian roulette at idx=[%d] mediaid=[%d], ref=[%d]\n", idx1d, mediaid, gcfg->doreflect));

                if (launchnewphoton<ispencil, isreflect, islabel, issvmc, ispolarized, isrfforward>(&p, &v, &s, &f, &rv, flipdir, &prop, &idx1d, field, &mediaid, &w0, (mediaidold & DET_MASK), ppath,
                        n_det, detectedphoton, t, (RandType*)(sharedmem + sizeof(float) * (gcfg->nphaselen + gcfg->nanglelen) + threadIdx.x * gcfg->issaveseed * RAND_BUF_LEN * sizeof(RandType)),
                        media, srcpattern, idx, (RandType*)n_seed, seeddata, gdebugdata, gprogress, photontof, &nuvox)) {
                    break;
                }

                isdet = mediaid & DET_MASK;
                mediaid &= MED_MASK;

                if (isrfforward) {
                    w_re = w0_re = p.w;
                    w_im = w0_im = 0.f;
                }

                if (issvmc) {
                    testint = 1;
                }

                continue;
            }
        }

        /** do boundary reflection/transmission */
        if (isreflect) {
            if (gcfg->mediaformat < 100 && !issvmc) {
                updateproperty<islabel, issvmc>(&prop, mediaid, t, idx1d, media, (float3*)&p, &nuvox, flipdir);    //< optical property across the interface
            }

            if (issvmc && hitintf) {
                if (gproperty[SV_LOWER(nuvox.sv)].w != gproperty[SV_UPPER(nuvox.sv)].w) {
                    nuvox.nv = -nuvox.nv; // flip normal vector back for reflection/refraction computation
                    nuvox.pd = -nuvox.pd;

                    if (reflectray(n1, (float3*) & (v), &rv, &nuvox, &prop, t)) { // true if photon transmits to background media
                        if (launchnewphoton<ispencil, isreflect, islabel, issvmc, ispolarized, isrfforward>(&p, &v, &s, &f, &rv, flipdir, &prop, &idx1d, field, &mediaid, &w0, (mediaidold & DET_MASK),
                                ppath, n_det, detectedphoton, t, (RandType*)(sharedmem + sizeof(float) * (gcfg->nphaselen + gcfg->nanglelen) + threadIdx.x * gcfg->issaveseed * RAND_BUF_LEN * sizeof(RandType)),
                                media, srcpattern, idx, (RandType*)n_seed, seeddata, gdebugdata, gprogress, photontof, &nuvox)) {
                            break;
                        }

                        isdet = mediaid & DET_MASK;
                        mediaid &= MED_MASK;

                        if (isrfforward) {
                            w_re = w0_re = p.w;
                            w_im = w0_im = 0.f;
                        }

                        testint = 1; //< launch new photon, enable ray-interafece inter. test for next step
                        continue;
                    }
                } else {
                    *((float4*)(&prop)) = gproperty[SV_CURLABEL(nuvox.sv)];
                }
            } else {
                if (((mediaid && gcfg->doreflect) // if at an internal boundary, check cfg.isreflect flag
                        || (mediaid == 0 &&  // or if out of bbx or enters 0-voxel
                            (((isdet & 0xF) == bcUnknown && gcfg->doreflect) // if cfg.bc is "_", check cfg.isreflect
                             || (((isdet & 0xF) == bcReflect || (isdet & 0xF) == bcMirror)))))  // or if cfg.bc is 'r' or 'm'
                        && (((isdet & 0xF) == bcMirror) || n1 != ((gcfg->mediaformat < 100) ? (prop.n) : (gproperty[(mediaid > 0 && gcfg->mediaformat >= 100) ? 1 : mediaid].w)))) {
                    float Rtotal = 1.f;
                    float cphi, sphi, stheta, ctheta, tmp0, tmp1;

                    if (!issvmc) {
                        updateproperty<islabel, issvmc>(&prop, mediaid, t, idx1d, media, (float3*)&p, &nuvox, flipdir);
                    }

                    tmp0 = n1 * n1;
                    tmp1 = prop.n * prop.n;
                    cphi = fabsf( (flipdir[3] == 0) ? v.x : (flipdir[3] == 1 ? v.y : v.z)); // cos(si)
                    sphi = 1.f - cphi * cphi;      // sin(si)^2

                    len = 1.f - tmp0 / tmp1 * sphi; //1-[n1/n2*sin(si)]^2 = cos(ti)^2
                    GPUDEBUG(("ref total ref=%f\n", len));

                    if (len > 0.f && (isdet & 0xF) != bcMirror) { //< if no total internal reflection, or not mirror bc
                        ctheta = tmp0 * cphi * cphi + tmp1 * len;
                        stheta = 2.f * n1 * prop.n * cphi * sqrtf(len);
                        Rtotal = (ctheta - stheta) / (ctheta + stheta);
                        ctheta = tmp1 * cphi * cphi + tmp0 * len;
                        Rtotal = (Rtotal + (ctheta - stheta) / (ctheta + stheta)) * 0.5f;
                        GPUDEBUG(("Rtotal=%f\n", Rtotal));
                    } //< else, total internal reflection

                    if (gcfg->debuglevel & (MCX_DEBUG_MOVE | MCX_DEBUG_MOVE_ONLY)) {
                        if (ispolarized && gcfg->istrajstokes) {
                            savedebugstokes(&p, &s, MCX_TRAJ_ID(f.ndone, idx), gdebugdata, (int)ppath[gcfg->w0offset - 1]);
                        } else {
                            savedebugdata(&p, MCX_TRAJ_ID(f.ndone, idx), gdebugdata, (int)ppath[gcfg->w0offset - 1]);
                        }
                    }

                    if (Rtotal < 1.f // if total internal reflection does not happen
                            && (!(mediaid == 0 && ((isdet & 0xF) == bcMirror))) // if out of bbx and cfg.bc is not 'm'
                            && rand_next_reflect(t) > Rtotal) { // and if photon chooses the transmission path, then do transmission
                        transmit(&v, n1, prop.n, flipdir[3]);

                        if (mediaid == 0 || (issvmc && SV_CURLABEL(nuvox.sv) == 0)) {
                            GPUDEBUG(("transmit to air, relaunch\n"));

                            if (launchnewphoton<ispencil, isreflect, islabel, issvmc, ispolarized, isrfforward>(&p, &v, &s, &f, &rv, flipdir, &prop, &idx1d, field, &mediaid, &w0,
                                    (((idx1d == OUTSIDE_VOLUME_MAX && gcfg->bc[9 + flipdir[3]]) || (idx1d == OUTSIDE_VOLUME_MIN && gcfg->bc[6 + flipdir[3]])) ? OUTSIDE_VOLUME_MIN : (mediaidold & DET_MASK)),
                                    ppath, n_det, detectedphoton, t, (RandType*)(sharedmem + sizeof(float) * (gcfg->nphaselen + gcfg->nanglelen) + threadIdx.x * gcfg->issaveseed * RAND_BUF_LEN * sizeof(RandType)),
                                    media, srcpattern, idx, (RandType*)n_seed, seeddata, gdebugdata, gprogress, photontof, &nuvox)) {
                                break;
                            }

                            isdet = mediaid & DET_MASK;
                            mediaid &= MED_MASK;

                            if (isrfforward) {
                                w_re = w0_re = p.w;
                                w_im = w0_im = 0.f;
                            }

                            if (issvmc) {
                                testint = 1;
                            }

                            continue;
                        }

                        GPUDEBUG(("do transmission\n"));
                        rv = float3(__fdividef(1.f, v.x), __fdividef(1.f, v.y), __fdividef(1.f, v.z));
                    } else { //< do reflection
                        GPUDEBUG(("ref faceid=%d p=[%f %f %f] v_old=[%f %f %f]\n", flipdir[3], p.x, p.y, p.z, v.x, v.y, v.z));
                        /* Flip the velocity component normal to the reflecting face. The branchless
                         * form is required for correctness on ROCm: at -O1 and above, the AMDGPU
                         * backend miscompiles a runtime-branch-selected in-place float negation
                         * (the equivalent ternary/if-else that negates only v.x, v.y, or v.z based
                         * on flipdir[3]) and drops the negation, leaving the reflected photon
                         * heading back out of the volume. That silently broke boundary reflection
                         * (cube60b absorbed ~18% instead of ~27%). Multiplying every component by a
                         * per-component sign compiles correctly and is arithmetically identical. */
                        v.x *= (flipdir[3] == 0) ? -1.f : 1.f;
                        v.y *= (flipdir[3] == 1) ? -1.f : 1.f;
                        v.z *= (flipdir[3] == 2) ? -1.f : 1.f;
                        rv = float3(__fdividef(1.f, v.x), __fdividef(1.f, v.y), __fdividef(1.f, v.z));
                        (flipdir[3] == 0) ?
                        (p.x = mcx_nextafterf(__float2int_rn(p.x), (v.x > 0.f) - (v.x < 0.f))) :
                        ((flipdir[3] == 1) ?
                         (p.y = mcx_nextafterf(__float2int_rn(p.y), (v.y > 0.f) - (v.y < 0.f))) :
                         (p.z = mcx_nextafterf(__float2int_rn(p.z), (v.z > 0.f) - (v.z < 0.f))) );
                        (flipdir[3] == 0) ? (flipdir[0] = floorf(p.x)) : ((flipdir[3] == 1) ? (flipdir[1] = floorf(p.y)) : (flipdir[2] = floorf(p.z))) ;
                        GPUDEBUG(("ref p_new=[%f %f %f] v_new=[%f %f %f]\n", p.x, p.y, p.z, v.x, v.y, v.z));
                        idx1d = idx1dold;
                        mediaid = (mcx_media_load(media, idx1d) & MED_MASK);
                        updateproperty<islabel, issvmc>(&prop, mediaid, t, idx1d, media, (float3*)&p, &nuvox, flipdir); //< optical property across the interface

                        if (issvmc && SV_CURLABEL(nuvox.sv) == 0) { // terminate photon if photon is reflected to background medium
                            if (launchnewphoton<ispencil, isreflect, islabel, issvmc, ispolarized, isrfforward>(&p, &v, &s, &f, &rv, flipdir, &prop, &idx1d, field, &mediaid, &w0, (mediaidold & DET_MASK),
                                    ppath, n_det, detectedphoton, t, (RandType*)(sharedmem + sizeof(float) * (gcfg->nphaselen + gcfg->nanglelen) + threadIdx.x * gcfg->issaveseed * RAND_BUF_LEN * sizeof(RandType)),
                                    media, srcpattern, idx, (RandType*)n_seed, seeddata, gdebugdata, gprogress, photontof, &nuvox)) {
                                break;
                            }

                            isdet = mediaid & DET_MASK;
                            mediaid &= MED_MASK;

                            if (isrfforward) {
                                w_re = w0_re = p.w;
                                w_im = w0_im = 0.f;
                            }

                            testint = 1;
                            continue;
                        }

                        n1 = prop.n;
                    }
                } else if (gcfg->mediaformat < 100 && !issvmc) {
                    updateproperty<islabel, issvmc>(&prop, mediaidold, t, idx1d, media, (float3*)&p, &nuvox, flipdir);
                }
            }
        } else {
            if (issvmc) {
                *((float4*)(&prop)) = gproperty[SV_CURLABEL(nuvox.sv)];
            }
        }

        if (mediaid == 0 || idx1d == OUTSIDE_VOLUME_MIN || idx1d == OUTSIDE_VOLUME_MAX) {
            printf("ERROR: should never happen! mediaid=%d idx1d=%X isreflect=%d gcfg->doreflect=%d n1=%f n2=%f isdet=%d flipdir[3]=%d p=(%f %f %f)[%d %d %d]\n", mediaid, idx1d, isreflect, gcfg->doreflect, n1, prop.n, isdet, flipdir[3], p.x, p.y, p.z, flipdir[0], flipdir[1], flipdir[2]);
            return;
        }
    }

    /** return the accumulated total energyloss and launched energy back to the host */
    genergy[idx << 1]    = ppath[gcfg->partialdata];
    genergy[(idx << 1) + 1] = ppath[gcfg->partialdata + 1];

    if (gcfg->issaveref > 1) {
        *detectedphoton = gcfg->maxdetphoton;
    }

    /** for debugging purposes, we also pass the last photon states back to the host for printing */
    n_pos[idx] = *((float4*)(&p));
    n_dir[idx] = *((float4*)(&v));
    n_len[idx] = *((float4*)(&f));
}

/**
 *  assert cuda memory allocation result
 */

void mcx_cu_assess(cudaError_t cuerr, const char* file, const int linenum) {
    if (cuerr != cudaSuccess) {
#ifndef MCX_DISABLE_CUDA_DEVICE_RESET
        cudaDeviceReset();
#endif
        mcx_error(-(int)cuerr, (char*)cudaGetErrorString(cuerr), file, linenum);
    }
}

/**
 * @brief Utility function to calculate the GPU stream processors (cores) per SM
 *
 * Obtain GPU core number per MP, this replaces
 * ConvertSMVer2Cores() in libcudautils to avoid
 * extra dependency.
 *
 * @param[in] v1: the major version of an NVIDIA GPU
 * @param[in] v2: the minor version of an NVIDIA GPU
 */

int mcx_corecount(int v1, int v2) {
    int v = v1 * 10 + v2;

    if (v < 20) {
        return 8;
    } else if (v < 21) {
        return 32;
    } else if (v < 30) {
        return 48;
    } else if (v < 50) {
        return 192;
    } else if (v < 60 || v == 61 || v == 62 || v >= 86) {
        return 128;
    } else {
        return 64;
    }
}

/**
 * @brief Utility function to calculate the maximum blocks per SM
 *
 *
 * @param[in] v1: the major version of an NVIDIA GPU
 * @param[in] v2: the minor version of an NVIDIA GPU
 */

int mcx_smxblock(int v1, int v2) {
    int v = v1 * 10 + v2;

    if (v < 30) {
        return 8;
    } else if (v < 50) {
        return 16;
    } else {
        return 32;
    }
}

/**
 * @brief Utility function to calculate the maximum blocks per SM
 *
 *
 * @param[in] v1: the major version of an NVIDIA GPU
 * @param[in] v2: the minor version of an NVIDIA GPU
 */

int mcx_threadmultiplier(int v1, int v2) {
    int v = v1 * 10 + v2;

    if (v <= 75) {
        return 1;
    } else {
        return 2;
    }
}


/**
 * @brief Utility function to query GPU info and set active GPU
 *
 * This function query and list all available GPUs on the system and print
 * their parameters. This is used when -L or -I is used.
 *
 * @param[in,out] cfg: the simulation configuration structure
 * @param[out] info: the GPU information structure
 */

int mcx_list_gpu(Config* cfg, GPUInfo** info) {

#if __DEVICE_EMULATION__
    return 1;
#else
    int dev;
    int deviceCount, activedev = 0, nmatched = 0;
    char devpattern[MAX_DEVICE] = {'\0'};

    cudaError_t cuerr = cudaGetDeviceCount(&deviceCount);

    if (cuerr != cudaSuccess) {
        if (cuerr == (cudaError_t)30) {
            mcx_error(-(int)cuerr, T_("A CUDA-capable GPU is not found or configured"), __FILE__, __LINE__);
        }

        CUDA_ASSERT(cuerr);
    }

    if (deviceCount == 0) {
        MCX_FPRINTF(cfg->flog, S_RED "%s\n" S_RESET, T_("ERROR: No CUDA-capable GPU device found"));
        return 0;
    }

    *info = (GPUInfo*)calloc(deviceCount, sizeof(GPUInfo));

    if (cfg->gpuid && cfg->gpuid > deviceCount) {
        MCX_FPRINTF(cfg->flog, S_RED "%s\n" S_RESET, T_("ERROR: Specified GPU ID is out of range"));

        if (*info) {
            free(*info);
            *info = NULL;
        }

        return 0;
    }

    /* a device name pattern (-G 4070, cfg.gpuid='titan:2') selects the device by its name below */
    if (cfg->isgpuinfo != 3 && mcx_isdevicename(cfg->deviceid)) {
        memcpy(devpattern, cfg->deviceid, MAX_DEVICE - 1);  /* devpattern ends with a 0, a full deviceid may not */
        memset(cfg->deviceid, '0', MAX_DEVICE);
    }

    // scan from the first device
    for (dev = 0; dev < deviceCount; dev++) {
        cudaDeviceProp dp;
        CUDA_ASSERT(cudaGetDeviceProperties(&dp, dev));

        if (devpattern[0] && mcx_devicenamematch(devpattern, dp.name, &nmatched)) {
            cfg->deviceid[dev] = '1';
        }

        if (cfg->isgpuinfo == 3) {
            activedev++;
        } else if (cfg->deviceid[dev] == '1') {
            cfg->deviceid[dev] = '\0';
            cfg->deviceid[activedev] = dev + 1;
            activedev++;
        }

        strncpy((*info)[dev].name, dp.name, MAX_SESSION_LENGTH);
        (*info)[dev].id = dev + 1;
        (*info)[dev].devcount = deviceCount;
        (*info)[dev].major = dp.major;
        (*info)[dev].minor = dp.minor;
        (*info)[dev].globalmem = dp.totalGlobalMem;
        (*info)[dev].constmem = dp.totalConstMem;
        (*info)[dev].sharedmem = dp.sharedMemPerBlock;
        (*info)[dev].regcount = dp.regsPerBlock;
#if CUDA_VERSION >= 13000
        cudaDeviceGetAttribute(&((*info)[dev].clock), cudaDevAttrClockRate, dev);
#else
        (*info)[dev].clock = dp.clockRate;
#endif
        (*info)[dev].sm = dp.multiProcessorCount;
        (*info)[dev].core = dp.multiProcessorCount * mcx_corecount(dp.major, dp.minor);
        (*info)[dev].maxmpthread = dp.maxThreadsPerMultiProcessor;
        (*info)[dev].maxgate = cfg->maxgate;
        (*info)[dev].autoblock = MAX((*info)[dev].maxmpthread / mcx_smxblock(dp.major, dp.minor), 64);

        if ((*info)[dev].autoblock == 0) {
            MCX_FPRINTF(cfg->flog, S_RED "%s\n" S_RESET, T_("WARNING: maxThreadsPerMultiProcessor can not be detected"));
            (*info)[dev].autoblock = 64;
        }

        (*info)[dev].autothread = (*info)[dev].autoblock * mcx_smxblock(dp.major, dp.minor) * (*info)[dev].sm * mcx_threadmultiplier(dp.major, dp.minor);

        if (strncmp(dp.name, "Device Emulation", 16)) {
            if (cfg->isgpuinfo) {
                MCX_FPRINTF(stdout, S_BLUE"=============================   %s  ================================\n" S_RESET, T_("GPU Information"));
                MCX_FPRINTF(stdout, "Device %d of %d:\t\t%s\n", (*info)[dev].id, (*info)[dev].devcount, (*info)[dev].name);
                MCX_FPRINTF(stdout, "Compute Capability:\t%u.%u\n", (*info)[dev].major, (*info)[dev].minor);
                MCX_FPRINTF(stdout, "Global Memory:\t\t%.0f B\nConstant Memory:\t%.0f B\n"
                            "Shared Memory:\t\t%.0f B\nRegisters:\t\t%u\nClock Speed:\t\t%.2f GHz\n",
                            (double)(*info)[dev].globalmem, (double)(*info)[dev].constmem,
                            (double)(*info)[dev].sharedmem, (unsigned int)(*info)[dev].regcount, (*info)[dev].clock * 1e-6f);
#if CUDART_VERSION >= 2000
                MCX_FPRINTF(stdout, "Number of SMs:\t\t%u\nNumber of Cores:\t%u\n",
                            (*info)[dev].sm, (*info)[dev].core);
#endif
                MCX_FPRINTF(stdout, "Auto-thread:\t\t%d\n", (*info)[dev].autothread);
                MCX_FPRINTF(stdout, "Auto-block:\t\t%d\n", (*info)[dev].autoblock);
            }
        }
    }

    if (cfg->isgpuinfo == 2 && cfg->parentid == mpStandalone) { //list GPU info only
        exit(0);
    }

    if (devpattern[0]) {
        mcx_devicenamecheck(devpattern, nmatched);
    }

    if (activedev < MAX_DEVICE) {
        cfg->deviceid[activedev] = '\0';
    }

    return activedev;
#endif
}


/**
 * @brief Master host code for the MCX simulation kernel (!!!Important!!!)
 *
 * This function is the master host code for the MCX kernel. It is responsible
 * for initializing all GPU variables, copy data from host to GPU, launch the
 * kernel for simulation, wait for competion, and retrieve the results.
 *
 * @param[in,out] cfg: the simulation configuration structure
 * @param[in] gpu: the GPU information structure
 */

void mcx_run_simulation(Config* cfg, GPUInfo* gpu) {

    int i, iter;
    float  minstep = 1.f; //MIN(MIN(cfg->steps.x,cfg->steps.y),cfg->steps.z);

    /** \c p0 - initial photon positions for pencil/isotropic/cone beams, used to initialize \c{p={x,y,z,w}} state in the GPU kernel */
    float4 p0 = cfg->srcpos;

    /** \c c0 - initial photon direction state, used to initialize \c{MCXdir v={vx,vy,vz,}} state in the GPU kernel */
    float4 c0 = cfg->srcdir;

    /** \c stokesvec - initial photon polarization state, described by Stokes Vector */
    float4 s0 = (float4)cfg->srciquv;

    float3 maxidx = float3(cfg->dim.x, cfg->dim.y, cfg->dim.z);
    uint timegate = 0, totalgates, threadid = 0;
    int gpuid;

    /** \c gpuphoton - number of photons to be simulated per thread, determined by total workload and thread number */
    size_t gpuphoton = 0;

    /** \c photoncount - number of completed photons returned by all thread, output */
    size_t photoncount = 0;

    unsigned int printnum;
    unsigned int tic, tic0, tic1, toc = 0, debuglen = MCX_DEBUG_REC_LEN + (cfg->istrajstokes << 2);
    size_t fieldlen;
    uint3 cp0 = cfg->crop0, cp1 = cfg->crop1;
    uint2 cachebox;
    uint4 dimlen;
    float Vvox, fullload = 0.f;

    /** \c mcgrid - GPU grid size, only use 1D grid, used when launching the kernel in cuda <<<>>> operator */
    dim3 mcgrid;

    /** \c mcblock - GPU block size, only use 1D block, used when launching the kernel in cuda <<<>>> operator */
    dim3 mcblock;

    /** \c sharedbuf - shared memory buffer length to be requested, used when launching the kernel in cuda <<<>>> operator */
    uint sharedbuf = 0;

    /** \c dimxyz - output volume variable \c field voxel count, Nx*Ny*Nz*Ns where Ns=cfg.srcnum is the pattern number for photon sharing */
    size_t dimxyz = cfg->dim.x * cfg->dim.y * cfg->dim.z * ((cfg->srctype == MCX_SRC_PATTERN || cfg->srctype == MCX_SRC_PATTERN3D) ? cfg->srcnum : mcx_fieldslots(cfg));

    /** \c media - input volume representing the simulation domain, format specified in cfg.mediaformat, read-only */
    uint*  media = (uint*)(cfg->vol);

    /** \c field - output volume to store GPU computed fluence, length is \c dimxyz */
    float*  field;

    /** \c rfimag - imaginary part of the RF Jacobian, length is \c dimxyz */
    OutputType*  rfimag = NULL;


    /** \c Ppos - per-thread photon state initialization host buffers */
    float4* Ppos, *Pdir, *Plen, *Plen0;

    /** \c Pseed - per-thread RNG seed initialization host buffers */
    uint*   Pseed;

    /** \c hostrng - the host RNG that fills Pseed, seeded per GPU thread */
    MCXHostRNG hostrng;

    /** \c Pdet - output host buffer to store detected photon partial-path and other per-photon data */
    float*  Pdet;

    /** \c energy - output host buffers to accummulate total launched/absorbed energy per thread, needed for normalization */
    float*  energy;

    /** \c srcpw, \c energytot, \c energyabs - output host buffers to accummulate total launched/absorbed energy per pattern in photon sharing, needed for normalization of multi-pattern simulations */
    float*  srcpw = NULL, *energytot = NULL, *energyabs = NULL; // for multi-srcpattern

    /** \c seeddata - output buffer to store RNG initial seeds for each detected photon for replay */
    RandType* seeddata = NULL;

    /** \c detected - total number of detected photons, output */
    uint    detected = 0;

    /** \c progress - pinned-memory variable as the progress bar during simulation, updated in GPU and visible from host */
    volatile int* progress;

#ifdef _WIN32
    /** \c updateprogress - CUDA event needed to avoid hanging on Windows, see https://forums.developer.nvidia.com/t/solved-how-to-update-host-memory-variable-from-device-during-opencl-kernel-execution/59409/5 */
    cudaEvent_t updateprogress = NULL;
#endif

    /** all pointers start with g___ are the corresponding GPU buffers to read/write host variables defined above */
    uint* gmedia;
    float4* gPpos, *gPdir, *gPlen, *gsmatrix = NULL;
    uint*   gPseed, *gdetected;
    int*    greplaydetid = NULL;
    float*  gPdet, *gsrcpattern = NULL, *genergy, *greplayw = NULL, *greplaytof = NULL, *gdebugdata = NULL, *ginvcdf = NULL, *gangleinvcdf = NULL;
    OutputType* gfield;
    RandType* gseeddata = NULL;
    volatile int* gprogress;

    /**
     *                            |----------------------------------------------->  hostdetreclen  <--------------------------------------|
     *                                      |------------------------>    partialdata   <-------------------|
     *host detected photon buffer: detid (1), partial_scat (#media), partial_path (#media), momontum (#media), p_exit (3), v_exit(3), w0 (1)
     *                                      |--------------------------------------------->    w0offset   <-----------------------------------------------||<----- w0 (#srcnum) ----->||<- RF replay (2)->|
     *gpu detected photon buffer:            partial_scat (#media), partial_path (#media), momontum (#media), E_escape (1), E_launch (1), w0 (1), srcid(1), w0_photonsharing (#srcnum)   cos(w*T),sin(w*T)
     */

    //< \c partialdata: per-photon buffer length for media-specific data, copy from GPU to host
    unsigned int partialdata = (cfg->medianum - 1) * (SAVE_NSCAT(cfg->savedetflag) + SAVE_PPATH(cfg->savedetflag) + SAVE_MOM(cfg->savedetflag));

    //< \c w0offset - offset in the per-photon buffer to the start of the photon sharing related data
    unsigned int w0offset = partialdata + 4;  //< the extra 4 numbers are total-escaped-energy, total-launched-energy, initial-weight, source_id

    //< \c hostdetreclen - host-side det photon data buffer per-photon length
    unsigned int hostdetreclen = partialdata + SAVE_DETID(cfg->savedetflag) + 3 * (SAVE_PEXIT(cfg->savedetflag) + SAVE_VEXIT(cfg->savedetflag)) + SAVE_W0(cfg->savedetflag) + 4 * SAVE_IQUV(cfg->savedetflag);

    //< \c is2d - flag to tell mcx if the simulation domain is 2D, set to 1 if any of the x/y/z dimensions has a length of 1
    unsigned int is2d = (cfg->dim.x == 1 ? 1 : (cfg->dim.y == 1 ? 2 : (cfg->dim.z == 1 ? 3 : 0)));

    /** \c param - constants to be used in the GPU, copied to GPU as \c gcfg, stored in the constant memory */
    MCXParam param = {cfg->steps, minstep, 0, 0, cfg->tend, R_C0* cfg->unitinmm,
                      (uint)cfg->issave2pt, (uint)cfg->isreflect, (uint)cfg->isrefint, (uint)cfg->issavedet, 1.f / cfg->tstep,
                      p0, c0, cfg->srcparam1, cfg->srcparam2, cfg->extrasrclen, cfg->srcid, s0, maxidx, uint4(0, 0, 0, 0),
                      cp0, cp1, uint2(0, 0), cfg->minenergy, cfg->sradius* cfg->sradius, minstep* R_C0* cfg->unitinmm, cfg->srctype,
                      cfg->voidtime, cfg->maxdetphoton,
                      cfg->medianum - 1, cfg->detnum, cfg->polmedianum, cfg->maxgate,
                      (uint)cfg->maxvoidstep, cfg->issaveseed > 0, (uint)cfg->issaveref, cfg->isspecular > 0, (uint)cfg->istrajstokes,
                      cfg->maxdetphoton * hostdetreclen, cfg->seed, (uint)cfg->outputtype, 0, 0, cfg->faststep,
                      cfg->debuglevel, cfg->savedetflag, hostdetreclen, partialdata, w0offset, cfg->mediabyte,
                      (uint)cfg->maxjumpdebug, cfg->gscatter, is2d, cfg->replaydet, cfg->srcnum,
                      cfg->nphase, cfg->nphase + (cfg->nphase & 0x1), cfg->nangle, cfg->nangle + (cfg->nangle & 0x1), cfg->omega,
                      (cfg->omega > 0.f&& cfg->seed != SEED_FROM_FILE) ? 1u : 0u    /*isrfforward*/
                     };

    param.skipradius2 = 0.f;

    /**
     * With cfg.sdmap, only the source and detector slots of its channels are simulated and stored:
     * the GPU sees them as the slots 1..nsrcslot, the first as the primary source (gcfg->src) and
     * the others as the extra sources, and only their detectors (the adjoint mode tells a detector
     * slot from the source slots by the detector count), so the kernel itself is unchanged
     */
    unsigned int nsrcslot = 0, Nsrc = cfg->extrasrclen + 1 - cfg->detnum;
    unsigned int* srcslots = mcx_getsrcslots(cfg, &nsrcslot);
    ExtraSrc* slotsrc = NULL;
    float4* slotdet = NULL;

    if (srcslots) {
        slotsrc = (ExtraSrc*)malloc(sizeof(ExtraSrc) * nsrcslot);
        slotdet = (float4*)malloc(sizeof(float4) * nsrcslot);
        param.detnum = 0;

        for (i = 0; i < (int)nsrcslot; i++) {
            if (srcslots[i] == 1) {
                slotsrc[i].srcpos = cfg->srcpos;
                slotsrc[i].srcdir = cfg->srcdir;
                slotsrc[i].srcparam1 = cfg->srcparam1;
                slotsrc[i].srcparam2 = cfg->srcparam2;
            } else {
                slotsrc[i] = cfg->srcdata[srcslots[i] - 2];
            }

            if (srcslots[i] > Nsrc) {
                slotdet[param.detnum++] = cfg->detpos[srcslots[i] - Nsrc - 1];
            }
        }

        memcpy(&param.src, slotsrc, sizeof(MCXSrc));
        param.extrasrclen = nsrcslot - 1;
    }

#ifdef USE_FIXEDPOINT
    {
        /** the most one voxel can receive in one run, times 2: energy, the launched weight; other outputs,
            the weight times the longest path (grid units), and per scattering event for the replayed
            WP/DCS/RFmus outputs, in ns for the TOF outputs. In a forward run where every labeled medium
            absorbs, a photon's weight decays along its path, so its weighted path is at most 1/mua_min
            (2/mua_min allows for Russian roulette); replayed weights do not decay, and continuous media
            have no label table, so those keep the longest path */
        double lmax = cfg->tend / R_C0 / cfg->unitinmm, lpath, k = 1.0, musmax = 0.0, muamin = 1e30, wmax = 1.0;

        for (i = 1; i < (int)cfg->medianum; i++) {
            musmax = MAX(musmax, (double)cfg->prop[i].mus);
            muamin = MIN(muamin, (double)cfg->prop[i].mua);
        }

        lpath = (cfg->seed != SEED_FROM_FILE && muamin > 0.0 && (cfg->mediabyte <= 4 || cfg->mediabyte == MEDIA_2LABEL_SPLIT
                 || cfg->mediabyte == MEDIA_2LABEL_MIX)) ? MIN(lmax, 2.0 / muamin) : lmax;

        int patlen = (cfg->srctype == MCX_SRC_PATTERN3D) ? (int)(cfg->srcparam1.x * cfg->srcparam1.y * cfg->srcparam1.z * cfg->srcnum)
                     : (int)(cfg->srcparam1.w * cfg->srcparam2.w * cfg->srcnum);

        for (i = 0; cfg->srcpattern && (cfg->srctype == MCX_SRC_PATTERN || cfg->srctype == MCX_SRC_PATTERN3D) && i < patlen; i++) {
            wmax = MAX(wmax, fabs(cfg->srcpattern[i]));
        }

        if (cfg->outputtype != otEnergy) {
            k = lpath * ((cfg->outputtype == otWP || cfg->outputtype == otDCS || cfg->outputtype == otWPTOF || cfg->outputtype == otRFmus) ? MAX(1.0, lmax * musmax) : 1.0)
                * ((cfg->outputtype == otWLTOF || cfg->outputtype == otWPTOF) ? MAX(1.0, cfg->tend * 1e9) : 1.0);
        }

        param.fixedscale = (float)exp2(floor(log2(4.611686018427388e18 / ((double)cfg->nphoton * wmax * MAX(k, 1.0) * 2.0))));
    }
#endif

    if (is2d) {
        /**
         *  is2d is only turn 1 if only 1 of the 3 dimension has a length of 1; if 2x or 3x of the dimension have a length of 1, use 3D mode
         */
        is2d = is2d * ((cfg->dim.x > 1) + (cfg->dim.y > 1) + (cfg->dim.z > 1) == 2);
        param.is2d = is2d;
    }

    /** Start multiple CPU threads using OpenMP, one thread for each GPU device to run simultaneously, \c threadid returns the current thread ID */
#ifdef _OPENMP
    threadid = omp_get_thread_num();
#endif

    if (srcslots && threadid == 0) {
        MCX_FPRINTF(cfg->flog, "%s: %u of %u\n", T_("source and detector slots used by sdmap"), nsrcslot, cfg->extrasrclen + 1);
    }

    if (threadid < MAX_DEVICE && cfg->deviceid[threadid] == '\0') {
        return;
    }

    /** Use \c threadid and cfg.deviceid, the compressed list of active GPU devices, to get the desired GPU ID for this thread */
    gpuid = cfg->deviceid[threadid] - 1;

    if (gpuid < 0) {
        mcx_error(-1, T_("GPU ID must be non-zero"), __FILE__, __LINE__);
    }

    /** Activate the corresponding GPU device */
    CUDA_ASSERT(cudaSetDevice(gpuid));

    /** Use the specified GPU's parameters, stored in gpu[gpuid] to determine the maximum time gates that it can hold */
    if (gpu[gpuid].maxgate == 0 && dimxyz > 0) {
        size_t needmem = dimxyz + cfg->nthread * sizeof(float4) * 4 + sizeof(float) * cfg->maxdetphoton * hostdetreclen + 10 * 1024 * 1024; /*keep 10M for other things*/
        gpu[gpuid].maxgate = (gpu[gpuid].globalmem - needmem) / (cfg->dim.x * cfg->dim.y * cfg->dim.z);
        gpu[gpuid].maxgate = MIN(((cfg->tend - cfg->tstart) / cfg->tstep + 0.5), gpu[gpuid].maxgate);
    }

    /** Updating host simulation configuration \c cfg, only allow the master thread to modify cfg, others are read-only */
    #pragma omp master
    {
        if (cfg->exportfield == NULL && cfg->issave2pt) {
            if (cfg->seed == SEED_FROM_FILE && cfg->replaydet == -1) {
                cfg->exportfield = (float*)calloc(sizeof(float) * dimxyz, gpu[gpuid].maxgate * (1 + (cfg->outputtype == otRF || cfg->outputtype == otRFmus)) * cfg->detnum);
            } else {
                cfg->exportfield = (float*)calloc(sizeof(float) * dimxyz, gpu[gpuid].maxgate * (1 + (cfg->outputtype == otRF || cfg->outputtype == otRFmus || (cfg->omega > 0.f && cfg->seed != SEED_FROM_FILE))));  /**< RF and RF adjoint: 2x for real+imag */
            }
        }

        /* a volume times its time gates that does not fit in memory gives NULL,
           which everything after this writes through */
        if (cfg->exportfield == NULL && cfg->issave2pt) {
            MCX_ERROR(-2, "not enough memory for the output: reduce Dim, the number of time gates, or the detectors replayed");
        }

        if (cfg->exportdetected == NULL) {
            cfg->exportdetected = (float*)malloc(hostdetreclen * cfg->maxdetphoton * sizeof(float));
        }

        if (cfg->issaveseed && cfg->seeddata == NULL) {
            cfg->seeddata = malloc(cfg->maxdetphoton * sizeof(RandType) * RAND_BUF_LEN);
        }

        cfg->detectedcount = 0;
        cfg->his.detected = 0;
        cfg->his.respin = cfg->respin;
        cfg->his.colcount = hostdetreclen;
        cfg->energytot = 0.f;
        cfg->energyabs = 0.f;
        cfg->energyesc = 0.f;
        cfg->runtime = 0;
    }
    #pragma omp barrier

    /** If domain is 2D, the initial photon launch direction in the singleton dimension is expected to be 0 */
    if (is2d) {
        float* vec = &(param.src.dir.x);

        if (ABS(vec[is2d - 1]) > EPS) {
            mcx_error(-1, T_("input domain is 2D, the initial direction can not have non-zero value in the singular dimension"), __FILE__, __LINE__);
        }
    }

    /** If autopilot mode is not used, the thread and block sizes are determined by user input from cfg.nthread and cfg.nblocksize */
    if (!cfg->autopilot) {
        uint gates = (uint)((cfg->tend - cfg->tstart) / cfg->tstep + 0.5);
        gpu[gpuid].autothread = cfg->nthread;
        gpu[gpuid].autoblock = cfg->nblocksize;

        if (cfg->maxgate == 0) {
            cfg->maxgate = gates;
        } else if (cfg->maxgate > gates) {
            cfg->maxgate = gates;
        }

        gpu[gpuid].maxgate = cfg->maxgate;
    }

    /** If total thread number is not integer multiples of block size, round it to the largest block size multiple */
    if (gpu[gpuid].autothread % gpu[gpuid].autoblock) {
        gpu[gpuid].autothread = (gpu[gpuid].autothread / gpu[gpuid].autoblock) * gpu[gpuid].autoblock;
    }

    /**
     * The per-thread photon data lives in shared memory and grows with the number of media when
     * the per-medium detected photon data is saved; with ~200 media it exceeded the per-block limit
     * and the kernel launch failed with "invalid argument". Halve the block size until it fits.
     */
    {
        size_t fixedbuf = (param.nphaselen + param.nanglelen) * sizeof(float);
        size_t threadbuf = cfg->issaveseed * (RAND_BUF_LEN * sizeof(RandType)) + sizeof(float) * (param.w0offset + cfg->srcnum + 2 * (cfg->outputtype == otRF || cfg->outputtype == otRFmus));
        int oldblock = gpu[gpuid].autoblock;

        while (gpu[gpuid].autoblock > 1 && !(gpu[gpuid].autoblock & 1) && fixedbuf + gpu[gpuid].autoblock * threadbuf > gpu[gpuid].sharedmem) {
            gpu[gpuid].autoblock >>= 1;
        }

        if (fixedbuf + gpu[gpuid].autoblock * threadbuf > gpu[gpuid].sharedmem) {
            mcx_error(-1, T_("the per-photon data does not fit in the GPU shared memory, reduce the number of media, the saved detected photon data (-w) or the block size (-T)"), __FILE__, __LINE__);
        }

        if (gpu[gpuid].autoblock != oldblock) {
            MCX_FPRINTF(cfg->flog, "%s: %d -> %d\n", T_("reduce block size to fit the shared memory"), oldblock, gpu[gpuid].autoblock);
        }
    }

    param.maxgate = gpu[gpuid].maxgate;

    /** If cfg.respin is positive, the output data have to be accummulated, so we use a double-buffer to retrieve and then accummulate */
    if (ABS(cfg->respin) > 1) {
        if (cfg->seed == SEED_FROM_FILE && cfg->replaydet == -1) {
            field = (float*)calloc(sizeof(float) * dimxyz, gpu[gpuid].maxgate * 2 * cfg->detnum);
        } else {
            field = (float*)calloc(sizeof(float) * dimxyz, gpu[gpuid].maxgate * 2);
        }
    } else {
        if (cfg->seed == SEED_FROM_FILE && cfg->replaydet == -1) {
            field = (float*)calloc(sizeof(float) * dimxyz, gpu[gpuid].maxgate * cfg->detnum); //the second half will be used to accumulate
        } else {
            field = (float*)calloc(sizeof(float) * dimxyz, gpu[gpuid].maxgate); //the second half will be used to accumulate
        }
    }

    #pragma omp master
    {
        /** Master thread computes total workloads, specified by users (or equally by default) for all active devices, stored as cfg.workload[gpuid] */
        fullload = 0.f;

        for (i = 0; cfg->deviceid[i]; i++) {
            fullload += cfg->workload[i];
        }

        if (fullload < EPS) {
            for (i = 0; cfg->deviceid[i]; i++) {
                cfg->workload[i] = gpu[cfg->deviceid[i] - 1].core;
            }
        }
    }
    #pragma omp barrier

    fullload = 0.f;

    for (i = 0; cfg->deviceid[i]; i++)
        if (cfg->workload[i] > 0.f) {
            fullload += cfg->workload[i];
        } else {
            mcx_error(-1, T_("workload was unspecified for an active device"), __FILE__, __LINE__);
        }

    /** Now we can determine how many photons to be simualated by multiplying the total photon by the relative ratio of per-device workload divided by the total workload */
    gpuphoton = (double)cfg->nphoton * cfg->workload[threadid] / fullload;

    if (gpuphoton == 0) {
        return;
    }

    /** Once per-thread photon number \c param.threadphoton is known, we distribute the remaiders, if any, to a subset of threads, one extra photon per thread, so we can get the exact total photon number */
    if (cfg->respin >= 1) {
        param.threadphoton = gpuphoton / gpu[gpuid].autothread;
        param.oddphotons = gpuphoton - param.threadphoton * gpu[gpuid].autothread;
    } else if (cfg->respin < 0) {
        param.threadphoton = gpuphoton / gpu[gpuid].autothread / (-cfg->respin);
        param.oddphotons = gpuphoton / (-cfg->respin) - param.threadphoton * gpu[gpuid].autothread;
    } else {
        mcx_error(-1, T_("respin number can not be 0, check your -r/--repeat input or cfg.respin value"), __FILE__, __LINE__);
    }

    /** Per-block photon quota for the dynamic photon dispatch, used only by -A 1; -A 0, -A 2 and replay use the static split */
    {
        int nblock = gpu[gpuid].autothread / gpu[gpuid].autoblock;
        int launchphoton = (int)(gpuphoton / ABS(cfg->respin));
        param.blockphoton = launchphoton / nblock;
        param.blockextra = launchphoton - param.blockphoton * nblock;
        param.dynload = (cfg->autopilot == 1 && cfg->seed != SEED_FROM_FILE);
    }

    /** Plain label volumes with at most 127 tissue types are uploaded as 1 byte/voxel; bit 7 carries DET_MASK */
    param.bytemedia = 0;

    if (cfg->mediabyte <= 4) { // label formats: 1, 2 or 4 bytes per voxel
        size_t nvox = (size_t)cfg->dim.x * cfg->dim.y * cfg->dim.z;
        param.bytemedia = 1;

        for (size_t v = 0; v < nvox; v++) {
            if ((media[v] & MED_MASK) > 127) {
                param.bytemedia = 0;
                break;
            }
        }
    }

    /** Total time gate number is computed */
    totalgates = (int)((cfg->tend - cfg->tstart) / cfg->tstep + 0.5);
    #pragma omp master

    /** Here we determine if the GPU memory of the current device can store all time gates, if not, disabling normalization */
    if (totalgates > gpu[gpuid].maxgate && cfg->isnormalized) {
        MCX_FPRINTF(cfg->flog, S_RED "WARNING: %d %d %d [%d %d %d] %s\n" S_RESET, totalgates, gpu[gpuid].maxgate, cfg->isnormalized, cfg->dim.x, cfg->dim.y, cfg->dim.z, T_("GPU memory can not hold all time gates, disabling normalization to allow multiple runs"));
        cfg->isnormalized = 0;
    }

    #pragma omp barrier

    dimlen.x = cfg->dim.x;
    dimlen.y = cfg->dim.y * cfg->dim.x;
    dimlen.z = cfg->dim.x * cfg->dim.y * cfg->dim.z;
    dimlen.w = gpu[gpuid].maxgate * ((cfg->srctype == MCX_SRC_PATTERN || cfg->srctype == MCX_SRC_PATTERN3D) ? cfg->srcnum : mcx_fieldslots(cfg));

    /** Here we decide the total output buffer, field's length. it is Nx*Ny*Nz*Nt*Ns */
    if (cfg->seed == SEED_FROM_FILE && cfg->replaydet == -1) {
        dimlen.w *= cfg->detnum;
        fieldlen = dimlen.z * dimlen.w;
    } else {
        fieldlen = dimlen.z * dimlen.w;
    }

    /** A 1D grid is determined by the total thread number and block size */
    mcgrid.x = gpu[gpuid].autothread / gpu[gpuid].autoblock;

    /** A 1D block is determined by the user specified block size, or by default, 64, determined emperically to get best performance */
    mcblock.x = gpu[gpuid].autoblock;

    mcx_hostrng_seed(&hostrng, (uint64_t)((cfg->seed > 0) ? cfg->seed : time(0)) + threadid);

    /** If "-D R" is used, we launch a special RNG testing kernel to retrieve random numbers from RNG and test for randomness */
    if (cfg->debuglevel & MCX_DEBUG_RNG) {
        #pragma omp master
        {
            float* rngfield;
            param.twin0 = cfg->tstart;
            param.twin1 = cfg->tend;
            Pseed = (uint*)malloc(sizeof(RandType) * RAND_BUF_LEN);

            for (i = 0; i < (int)(((sizeof(RandType)*RAND_BUF_LEN) >> 2)); i++) {
                Pseed[i] = mcx_rand_uint32(&hostrng);
            }

            CUDA_ASSERT(cudaMalloc((void**) &gPseed, sizeof(RandType)*RAND_BUF_LEN));
            CUDA_ASSERT(cudaMemcpy(gPseed, Pseed, sizeof(RandType)*RAND_BUF_LEN,  cudaMemcpyHostToDevice));
            CUDA_ASSERT(cudaMalloc((void**) &rngfield, sizeof(float)*fieldlen));
            CUDA_ASSERT(cudaMemset(rngfield, 0, sizeof(float)*fieldlen)); // cost about 1 ms
            CUDA_ASSERT(cudaMemcpyToSymbol(gcfg,   &param, sizeof(MCXParam), 0, cudaMemcpyHostToDevice));

            tic = StartTimer();
            MCX_FPRINTF(cfg->flog, "%s %lu %s ... \t", T_("generating"), fieldlen, T_("random numbers"));
            fflush(cfg->flog);
            mcx_test_rng <<< 1, 1>>>(rngfield, gPseed);
            tic1 = GetTimeMillis();
            MCX_FPRINTF(cfg->flog, "%s:  \t%d ms\n%s ... \t", T_("kernel complete"), tic1 - tic, T_("retrieving random numbers"));
            CUDA_ASSERT(cudaGetLastError());

            CUDA_ASSERT(cudaMemcpy(field, rngfield, sizeof(float)*dimxyz* gpu[gpuid].maxgate, cudaMemcpyDeviceToHost));
            MCX_FPRINTF(cfg->flog, "%s:\t%d ms\n\n", T_("transfer complete"), GetTimeMillis() - tic);
            fflush(cfg->flog);

            if (cfg->exportfield) {
                memcpy(cfg->exportfield, field, fieldlen * sizeof(float));
            }

#ifndef MCX_CONTAINER

            if (cfg->issave2pt && cfg->parentid == mpStandalone) {
                MCX_FPRINTF(cfg->flog, "%s ...\t", T_("saving data to file"));
                mcx_savedata(field, fieldlen, cfg);
                MCX_FPRINTF(cfg->flog, "%s : %d ms\n\n", T_("saving data complete"), GetTimeMillis() - tic);
                fflush(cfg->flog);
            }

#endif

            CUDA_ASSERT(cudaFree(rngfield));
            CUDA_ASSERT(cudaFree(gPseed));
            free(field);
            free(Pseed);

#ifndef MCX_DISABLE_CUDA_DEVICE_RESET
            CUDA_ASSERT(cudaDeviceReset());
#endif

        }
        #pragma omp barrier

        return;
    }

    /**
     * Allocate all host buffers to store input or output data
     */

    Ppos = (float4*)malloc(sizeof(float4) * gpu[gpuid].autothread); /** \c Ppos: host buffer for initial photon position+weight */
    Pdir = (float4*)malloc(sizeof(float4) * gpu[gpuid].autothread); /** \c Pdir: host buffer for initial photon direction */
    Plen = (float4*)malloc(sizeof(float4) * gpu[gpuid].autothread); /** \c Plen: host buffer for initial additional photon states */
    Plen0 = (float4*)malloc(sizeof(float4) * gpu[gpuid].autothread);
    energy = (float*)calloc(gpu[gpuid].autothread << 1, sizeof(float)); /** \c energy: host buffer for retrieving total launched and escaped energy of each thread */
    Pdet = (float*)calloc(cfg->maxdetphoton, sizeof(float) * (hostdetreclen)); /** \c Pdet: host buffer for retrieving all detected photon information */

    if (cfg->seed != SEED_FROM_FILE) {
        Pseed = (uint*)malloc(sizeof(RandType) * gpu[gpuid].autothread * RAND_BUF_LEN);    /** \c Pseed: RNG seed for each thread in non-replay mode, or */
    } else {
        Pseed = (uint*)malloc(sizeof(RandType) * cfg->nphoton * RAND_BUF_LEN);    /** \c Pseed: RNG seeds for photon replay in GPU threads */
    }

    /**
     * Allocate all GPU buffers to store input or output data
     */
    if (param.bytemedia) {
        CUDA_ASSERT(cudaMalloc((void**) &gmedia, (size_t)cfg->dim.x * cfg->dim.y * cfg->dim.z));
    } else if (cfg->mediabyte != MEDIA_2LABEL_SPLIT && cfg->mediabyte != MEDIA_ASGN_F2H) {
        CUDA_ASSERT(cudaMalloc((void**) &gmedia, sizeof(uint) * (cfg->dim.x * cfg->dim.y * cfg->dim.z)));
    } else {
        CUDA_ASSERT(cudaMalloc((void**) &gmedia, sizeof(uint) * (2 * cfg->dim.x * cfg->dim.y * cfg->dim.z)));
    }

    //CUDA_ASSERT(cudaBindTexture(0, texmedia, gmedia));
#ifdef USE_FIXEDPOINT
    /** one 64-bit integer per element and plane: Re, and Im for RF */
    size_t fieldbytes = sizeof(long long) * fieldlen * (((cfg->omega > 0.f && cfg->seed != SEED_FROM_FILE) || cfg->outputtype == otRFmus || cfg->outputtype == otRF) ? 2 : 1);
#else
    size_t fieldbytes = sizeof(OutputType) * fieldlen * ((cfg->omega > 0.f && cfg->seed != SEED_FROM_FILE) || cfg->outputtype == otRFmus ? 4 : SHADOWCOUNT);
#endif
    CUDA_ASSERT(cudaMalloc((void**) &gfield, fieldbytes));
    CUDA_ASSERT(cudaMalloc((void**) &gPpos, sizeof(float4)*gpu[gpuid].autothread));
    CUDA_ASSERT(cudaMalloc((void**) &gPdir, sizeof(float4)*gpu[gpuid].autothread));
    CUDA_ASSERT(cudaMalloc((void**) &gPlen, sizeof(float4)*gpu[gpuid].autothread));
    CUDA_ASSERT(cudaMalloc((void**) &gPdet, sizeof(float)*cfg->maxdetphoton * (hostdetreclen)));
    CUDA_ASSERT(cudaMalloc((void**) &gdetected, sizeof(uint)));
    CUDA_ASSERT(cudaMalloc((void**) &genergy, sizeof(float) * (gpu[gpuid].autothread << 1)));

    /**
     * Allocate pinned memory variable, progress, for real-time update during kernel run-time
     */
    CUDA_ASSERT(cudaHostAlloc((void**)&progress, sizeof(int), cudaHostAllocMapped));
    CUDA_ASSERT(cudaHostGetDevicePointer((void**)&gprogress, (void*)progress, 0));
    *progress = 0;

    if (cfg->debuglevel & (MCX_DEBUG_MOVE | MCX_DEBUG_MOVE_ONLY)) {
        CUDA_ASSERT(cudaMalloc((void**) &gdebugdata, sizeof(float) * (debuglen * cfg->maxjumpdebug)));
    }

    if (cfg->issaveseed) {
        seeddata = (RandType*)malloc(sizeof(RandType) * cfg->maxdetphoton * RAND_BUF_LEN);
        CUDA_ASSERT(cudaMalloc((void**) &gseeddata, sizeof(RandType)*cfg->maxdetphoton * RAND_BUF_LEN));
    }

    if (cfg->nphase) {
        CUDA_ASSERT(cudaMalloc((void**) &ginvcdf, sizeof(float)*cfg->nphase));
        CUDA_ASSERT(cudaMemcpy(ginvcdf, cfg->invcdf, sizeof(float)*cfg->nphase, cudaMemcpyHostToDevice));
    }

    if (cfg->nangle) {
        CUDA_ASSERT(cudaMalloc((void**) &gangleinvcdf, sizeof(float)*cfg->nangle));
        CUDA_ASSERT(cudaMemcpy(gangleinvcdf, cfg->angleinvcdf, sizeof(float)*cfg->nangle, cudaMemcpyHostToDevice));
    }

    if (cfg->polmedianum) {
        CUDA_ASSERT(cudaMalloc((void**) &gsmatrix, cfg->polmedianum * NANGLES * sizeof(float4)));
        CUDA_ASSERT(cudaMemcpy(gsmatrix, cfg->smatrix, cfg->polmedianum * NANGLES * sizeof(float4), cudaMemcpyHostToDevice));
    }

    /**
     * Allocate and copy data needed for photon replay, the needed variables include
     * \c gPseed per-photon seed to be replayed
     * \c greplayw per-photon initial weight
     * \c greplaytof per-photon time-of-flight time in s
     * \c greplaydetid per-photon index for each replayed photon
     */
    if (cfg->seed == SEED_FROM_FILE) {
        CUDA_ASSERT(cudaMalloc((void**) &gPseed, sizeof(RandType)*cfg->nphoton * RAND_BUF_LEN));
        CUDA_ASSERT(cudaMemcpy(gPseed, cfg->replay.seed, sizeof(RandType)*cfg->nphoton * RAND_BUF_LEN, cudaMemcpyHostToDevice));

        if (cfg->replay.weight) {
            CUDA_ASSERT(cudaMalloc((void**) &greplayw, sizeof(float)*cfg->nphoton));
            CUDA_ASSERT(cudaMemcpy(greplayw, cfg->replay.weight, sizeof(float)*cfg->nphoton, cudaMemcpyHostToDevice));
        }

        if (cfg->replay.tof) {
            CUDA_ASSERT(cudaMalloc((void**) &greplaytof, sizeof(float)*cfg->nphoton));
            CUDA_ASSERT(cudaMemcpy(greplaytof, cfg->replay.tof, sizeof(float)*cfg->nphoton, cudaMemcpyHostToDevice));
        }

        if (cfg->replay.detid) {
            CUDA_ASSERT(cudaMalloc((void**) &greplaydetid, sizeof(int)*cfg->nphoton));
            CUDA_ASSERT(cudaMemcpy(greplaydetid, cfg->replay.detid, sizeof(int)*cfg->nphoton, cudaMemcpyHostToDevice));
        }
    } else {
        CUDA_ASSERT(cudaMalloc((void**) &gPseed, sizeof(RandType)*gpu[gpuid].autothread * RAND_BUF_LEN));
    }

    /**
     * Allocate and copy source pattern buffer for 2D and 3D pattern sources
     */
    if (cfg->srctype == MCX_SRC_PATTERN) {
        CUDA_ASSERT(cudaMalloc((void**) &gsrcpattern, sizeof(float) * (int)(cfg->srcparam1.w * cfg->srcparam2.w * cfg->srcnum)));
    } else if (cfg->srctype == MCX_SRC_PATTERN3D) {
        CUDA_ASSERT(cudaMalloc((void**) &gsrcpattern, sizeof(float) * (int)(cfg->srcparam1.x * cfg->srcparam1.y * cfg->srcparam1.z * cfg->srcnum)));
    }

#ifndef SAVE_DETECTORS
    #pragma omp master

    /**
     * Saving detected photon is enabled by default, but in case if a user disabled this feature, a warning is printed
     */
    if (cfg->issavedet) {
        MCX_FPRINTF(cfg->flog, S_RED "%s\n" S_RESET, T_("WARNING: this MCX binary can not save partial path, please recompile mcx and make sure -D SAVE_DETECTORS is used by nvcc"));
        cfg->issavedet = 0;
    }

    #pragma omp barrier
#endif

    /**
     * Pre-compute array dimension strides to move in +-x/y/z dimension quickly in the GPU, stored in the constant memory
     */
    /** Inside the GPU kernel, volume is always assumbed to be col-major (like those generated by MATLAB or FORTRAN) */
    cachebox.x = (cp1.x - cp0.x + 1);
    cachebox.y = (cp1.y - cp0.y + 1) * (cp1.x - cp0.x + 1);

    param.dimlen = dimlen;
    param.cachebox = cachebox;

    memcpy(&(param.bc), cfg->bc, 12);
    Vvox = cfg->steps.x * cfg->steps.y * cfg->steps.z; /*Vvox: voxel volume in mm^3*/

    for (i = 0; i < gpu[gpuid].autothread; i++) {
        Ppos[i] = p0; // initial position
        Pdir[i] = c0;
        Plen[i] = float4(0.f, 0.f, param.minaccumtime, 0.f);
    }

    /**
     * Get ready to start GPU simulation here, clock is now ticking ...
     */
    tic = StartTimer();
    #pragma omp master

    if (cfg->printnum >= 0) {
        mcx_printheader(cfg);

#if defined(USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        MCX_FPRINTF(cfg->flog, "- %s: [AMD MCX] %s [%d.%d] on [%s]\n",
                    T_("code name"), T_("compiled by hipcc"), HIP_VERSION_MAJOR, HIP_VERSION_MINOR, __DATE__);
#elif defined(MCX_TARGET_NAME)
        MCX_FPRINTF(cfg->flog, "- %s: [%s] %s [%d.%d] for CUDA-arch [%d] on [%s]\n",
                    T_("code name"), MCX_TARGET_NAME, T_("compiled by nvcc"), __CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__, __CUDA_ARCH_LIST__, __DATE__);
#else
        MCX_FPRINTF(cfg->flog, "- %s: [Vanilla MCX] %s [%d.%d] for CUDA-arch [%d] on [%s]\n",
                    T_("code name"), T_("compiled by nvcc"), __CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__, __CUDA_ARCH_LIST__, __DATE__);
#endif

        // Validate source type
        if (cfg->srctype == -1) {
            MCX_ERROR(-1, "the specified source type is not supported");
        }

        MCX_FPRINTF(cfg->flog, "- %s: RNG [%s] %s [%d]\n", T_("compiled with"), MCX_RNG_NAME, T_("seed length"), (int)((sizeof(RandType)*RAND_BUF_LEN) >> 2));
        fflush(cfg->flog);
    }

    #pragma omp barrier

    /**
     * Copy all host buffers to the GPU
     */
    MCX_FPRINTF(cfg->flog, "\nGPU=%d (%s) threadph=%d extra=%d np=%.0f nthread=%d maxgate=%d repetition=%d\n", gpuid + 1, gpu[gpuid].name, param.threadphoton, param.oddphotons,
                (double)gpuphoton, gpu[gpuid].autothread, gpu[gpuid].maxgate, ABS(cfg->respin));
    MCX_FPRINTF(cfg->flog, "%s ...\t", T_("initializing streams"));
    fflush(cfg->flog);

    mcx_flush(cfg);

    if (param.bytemedia) {
        size_t nvox = (size_t)cfg->dim.x * cfg->dim.y * cfg->dim.z;
        unsigned char* bytemedia = (unsigned char*)malloc(nvox);

        for (size_t v = 0; v < nvox; v++) {
            bytemedia[v] = (unsigned char)((media[v] & 0x7FU) | ((media[v] & DET_MASK) >> 24));
        }

        CUDA_ASSERT(cudaMemcpy(gmedia, bytemedia, nvox, cudaMemcpyHostToDevice));
        free(bytemedia);
    } else if (cfg->mediabyte != MEDIA_2LABEL_SPLIT && cfg->mediabyte != MEDIA_ASGN_F2H) {
        CUDA_ASSERT(cudaMemcpy(gmedia, media, sizeof(uint)*cfg->dim.x * cfg->dim.y * cfg->dim.z, cudaMemcpyHostToDevice));
    } else {
        CUDA_ASSERT(cudaMemcpy(gmedia, media, sizeof(uint) * 2 * cfg->dim.x * cfg->dim.y * cfg->dim.z, cudaMemcpyHostToDevice));
    }

    CUDA_ASSERT(cudaMemcpy(genergy, energy, sizeof(float) * (gpu[gpuid].autothread << 1), cudaMemcpyHostToDevice));

    if (cfg->srcpattern) {
        if (cfg->srctype == MCX_SRC_PATTERN) {
            CUDA_ASSERT(cudaMemcpy(gsrcpattern, cfg->srcpattern, sizeof(float) * (int)(cfg->srcparam1.w * cfg->srcparam2.w * cfg->srcnum), cudaMemcpyHostToDevice));
        } else if (cfg->srctype == MCX_SRC_PATTERN3D) {
            CUDA_ASSERT(cudaMemcpy(gsrcpattern, cfg->srcpattern, sizeof(float) * (int)(cfg->srcparam1.x * cfg->srcparam1.y * cfg->srcparam1.z * cfg->srcnum), cudaMemcpyHostToDevice));
        }
    }

    /**
     * Copy constants to the constant memory on the GPU
     */
    CUDA_ASSERT(cudaMemcpyToSymbol(gproperty, cfg->prop,  cfg->medianum * sizeof(Medium), 0, cudaMemcpyHostToDevice));
    CUDA_ASSERT(cudaMemcpyToSymbol(gproperty, slotdet ? slotdet : cfg->detpos,  param.detnum * sizeof(float4), cfg->medianum * sizeof(Medium), cudaMemcpyHostToDevice));

    if (slotsrc) {
        CUDA_ASSERT(cudaMemcpyToSymbol(gproperty, slotsrc + 1,  param.extrasrclen * 4 * sizeof(float4), cfg->medianum * sizeof(Medium) + param.detnum * sizeof(float4), cudaMemcpyHostToDevice));
    } else if (cfg->srcdata) {
        CUDA_ASSERT(cudaMemcpyToSymbol(gproperty, cfg->srcdata,  cfg->extrasrclen * 4 * sizeof(float4), cfg->medianum * sizeof(Medium) + cfg->detnum * sizeof(float4), cudaMemcpyHostToDevice));
    }

    MCX_FPRINTF(cfg->flog, "%s : %d ms\n", T_("init complete"), GetTimeMillis() - tic);

    /**
     *  If one has to simulate a lot of time gates, using the GPU global memory
     *  requires extra caution. If the total global memory is bigger than the total
     *  memory to save all the snapshots, i.e. size(field)*(tend-tstart)/tstep, one
     *  simply sets gpu[gpuid].maxgate to the total gate number; this will run GPU kernel
     *  once. If the required memory is bigger than the video memory, set gpu[gpuid].maxgate
     *  to a number which fits, and the snapshot will be saved with an increment of
     *  gpu[gpuid].maxgate snapshots. In this case, the later simulations will restart from
     *  photon launching and exhibit redundancies.
     *
     *  The calculation of the energy conservation will only reflect the last simulation.
     */
    sharedbuf = (param.nphaselen + param.nanglelen) * sizeof(float) + gpu[gpuid].autoblock * (cfg->issaveseed * (RAND_BUF_LEN * sizeof(RandType)) + sizeof(float) * (param.w0offset + cfg->srcnum + 2 * (cfg->outputtype == otRF || cfg->outputtype == otRFmus)));

    MCX_FPRINTF(cfg->flog, "%s: %d bytes\n", T_("requesting shared memory"), sharedbuf);

    /**
     * Outer loop: loop over each time-gate-group, determined by the capacity of the global memory to hold the output data, in most cases, \c totalgates is 1
     */
    for (timegate = 0; timegate < totalgates; timegate += gpu[gpuid].maxgate) {

        /** Determine the start and end time of the current time-gate-group */
        param.twin0 = cfg->tstart + cfg->tstep * timegate;
        param.twin1 = param.twin0 + cfg->tstep * gpu[gpuid].maxgate;

        /** Copy param to the constant memory variable gcfg */
        CUDA_ASSERT(cudaMemcpyToSymbol(gcfg,   &param,     sizeof(MCXParam), 0, cudaMemcpyHostToDevice));

        MCX_FPRINTF(cfg->flog, S_CYAN"%s [%.2ens %.2ens] ...\n" S_RESET
                    , T_("launching MCX simulation for time window"), param.twin0 * 1e9, param.twin1 * 1e9);

        /**
         * Inner loop: loop over total number of repetitions specified by cfg.respin, results will be accumulated to \c field
         */
        for (iter = 0; iter < ABS(cfg->respin); iter++) {
            /**
             * Each repetition, we have to reset the output buffers, including \c gfield and \c gPdet
             */
            CUDA_ASSERT(cudaMemset(gfield, 0, fieldbytes)); // cost about 1 ms
            CUDA_ASSERT(cudaMemset(gPdet, 0, sizeof(float)*cfg->maxdetphoton * (hostdetreclen)));

            if (cfg->issaveseed) {
                CUDA_ASSERT(cudaMemset(gseeddata, 0, sizeof(RandType)*cfg->maxdetphoton * RAND_BUF_LEN));
            }

            CUDA_ASSERT(cudaMemset(gdetected, 0, sizeof(float)));

            if (cfg->debuglevel & (MCX_DEBUG_MOVE | MCX_DEBUG_MOVE_ONLY)) {
                uint jumpcount = 0;
                CUDA_ASSERT(cudaMemcpyToSymbol(gjumpdebug, &jumpcount, sizeof(uint), 0, cudaMemcpyHostToDevice));
            }

            CUDA_ASSERT(cudaMemcpy(gPpos,  Ppos,  sizeof(float4)*gpu[gpuid].autothread,  cudaMemcpyHostToDevice));
            CUDA_ASSERT(cudaMemcpy(gPdir,  Pdir,  sizeof(float4)*gpu[gpuid].autothread,  cudaMemcpyHostToDevice));
            CUDA_ASSERT(cudaMemcpy(gPlen,  Plen,  sizeof(float4)*gpu[gpuid].autothread,  cudaMemcpyHostToDevice));

            if (cfg->seed != SEED_FROM_FILE) {
                for (i = 0; i < gpu[gpuid].autothread * ((int)(sizeof(RandType)*RAND_BUF_LEN) >> 2); i++) {
                    Pseed[i] = mcx_rand_uint32(&hostrng);
                }

                CUDA_ASSERT(cudaMemcpy(gPseed, Pseed, sizeof(RandType)*gpu[gpuid].autothread * RAND_BUF_LEN,  cudaMemcpyHostToDevice));
            }

            /**
             * Start the clock for GPU-kernel only run-time here
             */
            tic0 = GetTimeMillis();
#ifdef _WIN32
            #pragma omp master
            {
                /**
                 * To avoid hanging, we need to use cudaEvent to force GPU to update the pinned memory for progress bar on Windows WHQL driver
                 */
                if (cfg->debuglevel & MCX_DEBUG_PROGRESS) {
                    CUDA_ASSERT(cudaEventCreate(&updateprogress));
                }
            }
#endif
            MCX_FPRINTF(cfg->flog, "%s%2d ... \n", T_("simulation run#"), iter + 1);
            fflush(cfg->flog);
            mcx_flush(cfg);

            /**
             * Determine template constants for compilers to build specialized binary instances to reduce branching
             * and thread-divergence. If not using template, the performance can take a 20% drop.
             */

            /** \c ispencil: template constant, if 1, launch photon code is dramatically simplified */
            int ispencil = (cfg->srctype == MCX_SRC_PENCIL && cfg->nangle == 0 && !(MCX_IS_ADJOINT_TYPE(cfg->outputtype) || cfg->srcid == -2));

            /** an isotropic (srcdir.w=nan) or Lambertian (-inf) pencil beam needs the full launch code, as in mcx-cl */
            if (isnan(cfg->srcdir.w) || (cfg->srcdir.w < 0.f && isinf(cfg->srcdir.w))) {
                ispencil = 0;
            }

            /** \c isref: template constant, if 1, perform boundary reflection, if 0, total-absorbion boundary, can simplify kernel */
            int isref = cfg->isreflect;

            /** \c issvmc: template constant, if 1, consider the input volume containing split-voxel data, see Yan2020 for details */
            int issvmc = (cfg->mediabyte == MEDIA_2LABEL_SPLIT);

            /** \c ispolarized: template constant, if 1, perform polarized light simulations, currently only supports label-based media */
            int ispolarized = (cfg->mediabyte <= 4) && (cfg->polmedianum > 0);

            /** Enable reflection flag when c or m flags are used in the cfg.bc boundary condition flags */
            for (i = 0; i < 6; i++)
                if (cfg->bc[i] == bcReflect || cfg->bc[i] == bcMirror) {
                    isref = 1;
                }

            /**
             * Launch GPU kernel using template constants. Here, the compiler will create 2^4=16 individually compiled
             * kernel PTX binaries for each combination of template variables. This creates bigger binary and slower
             * compilation time, but brings up to 20%-30% speed improvement on certain simulations.
             */
#ifdef MCX_UNITTEST
#define MCX_LAUNCH_MAIN_LOOP(a, b, c, d, e)  /**< host unit tests (test/unit) never launch the kernel, skip instantiating its template variants */
#else
#define MCX_LAUNCH_MAIN_LOOP(a, b, c, d, e)                                                                     \
    if (param.isrfforward) {                                                                                    \
        mcx_main_loop<a, b, c, d, e, 1> <<< mcgrid, mcblock, sharedbuf>>>(gmedia, gfield, genergy, gPseed, gPpos, gPdir, gPlen, gPdet, gdetected, gsrcpattern, greplayw, greplaytof, greplaydetid, gseeddata, gdebugdata, ginvcdf, gangleinvcdf, gsmatrix, gprogress);  \
    } else {                                                                                                    \
        mcx_main_loop<a, b, c, d, e, 0> <<< mcgrid, mcblock, sharedbuf>>>(gmedia, gfield, genergy, gPseed, gPpos, gPdir, gPlen, gPdet, gdetected, gsrcpattern, greplayw, greplaytof, greplaydetid, gseeddata, gdebugdata, ginvcdf, gangleinvcdf, gsmatrix, gprogress);  \
    }
#endif

            switch (ispencil * 10000 + (isref > 0) * 1000 + (cfg->mediabyte <= 4) * 100 + issvmc * 10 + ispolarized) {
                case 0:
                    MCX_LAUNCH_MAIN_LOOP(0, 0, 0, 0, 0);
                    break;

                // Used 88 registers, 464 bytes cmem[0], 320 bytes cmem[2]
                case 10:
                    MCX_LAUNCH_MAIN_LOOP(0, 0, 0, 1, 0);
                    break;

                // Used 112 registers, 464 bytes cmem[0], 348 bytes cmem[2]
                case 100:
                    MCX_LAUNCH_MAIN_LOOP(0, 0, 1, 0, 0);
                    break;

                // Used 92 registers, 464 bytes cmem[0], 320 bytes cmem[2]
                case 101:
                    MCX_LAUNCH_MAIN_LOOP(0, 0, 1, 0, 1);
                    break;

                // Used 96 registers, 464 bytes cmem[0], 328 bytes cmem[2]
                case 1000:
                    MCX_LAUNCH_MAIN_LOOP(0, 1, 0, 0, 0);
                    break;

                // Used 96 registers, 464 bytes cmem[0], 320 bytes cmem[2]
                case 1010:
                    MCX_LAUNCH_MAIN_LOOP(0, 1, 0, 1, 0);
                    break;

                // Used 130 registers, 464 bytes cmem[0], 432 bytes cmem[2]
                case 1100:
                    MCX_LAUNCH_MAIN_LOOP(0, 1, 1, 0, 0);
                    break;

                // Used 96 registers, 464 bytes cmem[0], 320 bytes cmem[2]
                case 1101:
                    MCX_LAUNCH_MAIN_LOOP(0, 1, 1, 0, 1);
                    break;

                // Used 96 registers, 464 bytes cmem[0], 328 bytes cmem[2]
                case 10000:
                    MCX_LAUNCH_MAIN_LOOP(1, 0, 0, 0, 0);
                    break;

                // Used 70 registers, 464 bytes cmem[0], 40 bytes cmem[2]
                case 10010:
                    MCX_LAUNCH_MAIN_LOOP(1, 0, 0, 1, 0);
                    break;

                // Used 80 registers, 464 bytes cmem[0], 68 bytes cmem[2]
                case 10100:
                    MCX_LAUNCH_MAIN_LOOP(1, 0, 1, 0, 0);
                    break;

                // Used 64 registers, 464 bytes cmem[0], 40 bytes cmem[2]
                case 10101:
                    MCX_LAUNCH_MAIN_LOOP(1, 0, 1, 0, 1);
                    break;

                // Used 72 registers, 464 bytes cmem[0], 52 bytes cmem[2]
                case 11000:
                    MCX_LAUNCH_MAIN_LOOP(1, 1, 0, 0, 0);
                    break;

                // Used 72 registers, 464 bytes cmem[0], 40 bytes cmem[2]
                case 11010:
                    MCX_LAUNCH_MAIN_LOOP(1, 1, 0, 1, 0);
                    break;

                // Used 80 registers, 464 bytes cmem[0], 152 bytes cmem[2]
                case 11100:
                    MCX_LAUNCH_MAIN_LOOP(1, 1, 1, 0, 0);
                    break;

                // Used 72 registers, 464 bytes cmem[0], 40 bytes cmem[2]
                case 11101:
                    MCX_LAUNCH_MAIN_LOOP(1, 1, 1, 0, 1);
                    break;
                    // Used 78 registers, 464 bytes cmem[0], 52 bytes cmem[2]
            }

            #pragma omp master
            {
                /**
                 * By now, the GPU kernel has been launched asynchronously, the master thread on the host starts
                 * reading a pinned memory variable, \c gprogress, to realtimely read the completed photon count
                 * updated inside the GPU kernel while it is running.
                 */
                if ((param.debuglevel & MCX_DEBUG_PROGRESS)) {
                    int p0 = 0, ndone = -1;
#ifdef _WIN32
                    CUDA_ASSERT(cudaEventRecord(updateprogress));
#endif
                    mcx_progressbar(-0.f, cfg);

                    do {
#ifdef _WIN32
                        cudaEventQuery(updateprogress);
#endif
                        /**
                         * host variable \c progress is pinned with the GPU variable \c gprogress, and can be
                         * updated by the GPU kernel from the device. We can read this variable to see how many
                         * photons are simulated.
                         */
                        ndone = *progress;

                        if (ndone > p0) {
                            /**
                             * Here we use the below formula to compute the 0-100% completion ratio.
                             * Only half of the threads updates the progress, and each thread only update
                             * the counter 5 times at 0%/25%/50%/75%/100% progress to minimize overhead while
                             * still providing a smooth progress bar.
                             */
                            mcx_progressbar(ndone / ((param.threadphoton >> 1) * 4.5f), cfg);
                            p0 = ndone;
                        }

                        sleep_ms(100);

                    } while (p0 < (int)((param.threadphoton >> 1) * 4.5f) && cudaStreamQuery(0) == cudaErrorNotReady);

                    /** the monitored threads may finish fewer photons than the estimate above, with dynamic
                     *  dispatch or when photons launched outside of the domain end before they are counted
                     *  (such as a source on the boundary), so also stop polling once the kernel has completed */

                    mcx_progressbar(1.0f, cfg);
                    MCX_FPRINTF(cfg->flog, "\n");
                    *progress = 0;
                }
            }
            /**
             * By calling \c cudaDeviceSynchronize, the host thread now waits for the completion of
             * the kernel, then start retrieving all GPU output data
             */
            CUDA_ASSERT(cudaDeviceSynchronize());
            /** Here, the GPU kernel is completely executed and returned */
            CUDA_ASSERT(cudaMemcpy(&detected, gdetected, sizeof(uint), cudaMemcpyDeviceToHost));

            /** now we can estimate and print the GPU-kernel-only runtime */
            tic1 = GetTimeMillis();
            toc += tic1 - tic0;
            MCX_FPRINTF(cfg->flog, "%s:  \t%d ms\n%s ... \t", T_("kernel complete"), tic1 - tic, T_("retrieving fields"));

            /**
             * If the GPU kernel crashed or terminated by error during execution, we need
             * to capture it by calling \c cudaGetLastError and terminate mcx if error happens
             */
            CUDA_ASSERT(cudaGetLastError());

            /**
             * Now, we start retrieving all output variables, and copy those to the corresponding host buffers
             */

            /** \c photoncount returns the actual completely simulated photons returned by GPU threads, no longer used */
            CUDA_ASSERT(cudaMemcpy(Plen0,  gPlen,  sizeof(float4)*gpu[gpuid].autothread, cudaMemcpyDeviceToHost));

            for (i = 0; i < gpu[gpuid].autothread; i++) {
                photoncount += int(Plen0[i].w + 0.5f);
            }

            /**
             * If '-D M' is specified, we retrieve photon trajectory data and store those to \c cfg.exportdebugdata and \c cfg.debugdatalen
             */
            if (cfg->debuglevel & (MCX_DEBUG_MOVE | MCX_DEBUG_MOVE_ONLY)) {
                uint debugrec = 0;
                CUDA_ASSERT(cudaMemcpyFromSymbol(&debugrec, gjumpdebug, sizeof(uint), 0, cudaMemcpyDeviceToHost));
                #pragma omp critical
                {
                    if (debugrec > 0) {
                        if (debugrec > cfg->maxjumpdebug) {
                            MCX_FPRINTF(cfg->flog, S_RED "%s (%d > %d), %s\n" S_RESET,
                                        T_("WARNING: the saved trajectory positions are more than what your have specified"), debugrec, cfg->maxjumpdebug,
                                        T_("please use the --maxjumpdebug option to specify a greater number"));
                        } else {
                            MCX_FPRINTF(cfg->flog, "%s: %u, total: %d\t", T_("saved trajectory positions"), debugrec, cfg->debugdatalen + debugrec);
                        }

                        debugrec = min(debugrec, cfg->maxjumpdebug);
                        cfg->exportdebugdata = (float*)realloc(cfg->exportdebugdata, (cfg->debugdatalen + debugrec) * debuglen * sizeof(float));
                        CUDA_ASSERT(cudaMemcpy(cfg->exportdebugdata + cfg->debugdatalen, gdebugdata, sizeof(float)*debuglen * debugrec, cudaMemcpyDeviceToHost));

                        for (i = 0; srcslots && i < (int)debugrec; i++) { /** the 6th value of a record is its slot on the GPU */
                            float* rec = cfg->exportdebugdata + (cfg->debugdatalen + i) * debuglen + 5;
                            *rec = (*rec >= 1.f && *rec <= nsrcslot) ? srcslots[(int)(*rec) - 1] : *rec;
                        }

                        cfg->debugdatalen += debugrec;
                    }
                }
            }

            /**
             * If photon detection is enabled and detectors are defined, we retrieve partial-path length data, among others, to \c cfg.exportdetected and \c detected
             */
#ifdef SAVE_DETECTORS

            if (cfg->issavedet) {
                CUDA_ASSERT(cudaMemcpy(Pdet, gPdet, sizeof(float)*cfg->maxdetphoton * (hostdetreclen), cudaMemcpyDeviceToHost));
                CUDA_ASSERT(cudaGetLastError());

                /** the detector (bits 0-15) and source slot (bits 16-31) of a detected photon are those on the GPU */
                if (srcslots && SAVE_DETID(cfg->savedetflag)) {
                    unsigned int nsrcused = nsrcslot - param.detnum;

                    for (i = 0; i < (int)MIN(detected, cfg->maxdetphoton); i++) {
                        int detid = (int)Pdet[i * hostdetreclen], k = detid >> 16, d = detid & 0xFFFF;
                        d = (d >= 1 && d <= (int)param.detnum) ? (int)(srcslots[nsrcused + d - 1] - Nsrc) : d;
                        k = (k >= 1 && k <= (int)nsrcslot) ? (int)srcslots[k - 1] : k;
                        Pdet[i * hostdetreclen] = (float)(d | (k << 16));
                    }
                }

                /**
                 * If photon seeds are needed for replay, here we retrieve the seed data
                 */
                if (cfg->issaveseed) {
                    CUDA_ASSERT(cudaMemcpy(seeddata, gseeddata, sizeof(RandType)*cfg->maxdetphoton * RAND_BUF_LEN, cudaMemcpyDeviceToHost));
                }

                if (detected > cfg->maxdetphoton) {
                    MCX_FPRINTF(cfg->flog, S_RED "%s (%d > %d), %s\n" S_RESET,
                                T_("WARNING: the detected photon number is more than what your have specified"), detected, cfg->maxdetphoton,
                                T_("please use the -H option to specify a greater number"));
                } else {
                    MCX_FPRINTF(cfg->flog, "%s " S_BOLD "" S_BLUE "%d %s" S_RESET", total: " S_BOLD "" S_BLUE "%.0f" S_RESET"\t", T_("detected"), detected, T_("photons"), (double)cfg->detectedcount + detected);
                }

                /**
                 * The detected photon dat retrieved from each thread/device are now concatenated to store in a single host buffer
                 */
                #pragma omp atomic
                cfg->his.detected += detected;
                detected = MIN(detected, cfg->maxdetphoton);

                /* realloc to 0 bytes, with no photon detected yet, would free the buffer */
                if (cfg->exportdetected && detected > 0) {
                    #pragma omp critical
                    {
                        cfg->exportdetected = (float*)realloc(cfg->exportdetected, (cfg->detectedcount + detected) * hostdetreclen * sizeof(float));

                        if (cfg->issaveseed && cfg->seeddata) {
                            cfg->seeddata = (RandType*)realloc(cfg->seeddata, (cfg->detectedcount + detected) * sizeof(RandType) * RAND_BUF_LEN);
                        }

                        memcpy(cfg->exportdetected + cfg->detectedcount * (hostdetreclen), Pdet, detected * (hostdetreclen)*sizeof(float));

                        if (cfg->issaveseed && cfg->seeddata) {
                            memcpy(((RandType*)cfg->seeddata) + cfg->detectedcount * RAND_BUF_LEN, seeddata, detected * sizeof(RandType)*RAND_BUF_LEN);
                        }

                        cfg->detectedcount += detected;
                    }
                }
            }

#endif
            mcx_flush(cfg);

            /**
             * Accumulate volumetric fluence from all threads/devices
             */
            if (cfg->issave2pt) {
                size_t i;
                int rffw = ((cfg->omega > 0.f && cfg->seed != SEED_FROM_FILE) || cfg->outputtype == otRFmus) ? 1 : 0;
                OutputType* rawfield = (OutputType*)malloc(sizeof(OutputType) * fieldlen * (rffw ? 4 : SHADOWCOUNT));
#ifdef USE_FIXEDPOINT
                {
                    /** convert the fixed-point Re (and Im) planes to the float layout merged below */
                    long long* q = (long long*)malloc(fieldbytes);
                    CUDA_ASSERT(cudaMemcpy(q, gfield, fieldbytes, cudaMemcpyDeviceToHost));
                    memset(rawfield, 0, sizeof(OutputType) * fieldlen * (rffw ? 4 : SHADOWCOUNT));

                    for (i = 0; i < fieldlen; i++) {
                        rawfield[i] = (OutputType)(q[i] / (double)param.fixedscale);

                        if (fieldbytes > sizeof(long long) * fieldlen) {
                            rawfield[i + (rffw ? 2 : 1) * fieldlen] = (OutputType)(q[i + fieldlen] / (double)param.fixedscale);
                        }
                    }

                    free(q);
                }
#else
                CUDA_ASSERT(cudaMemcpy(rawfield, gfield, sizeof(OutputType)*fieldlen * (rffw ? 4 : SHADOWCOUNT), cudaMemcpyDeviceToHost));
#endif
                MCX_FPRINTF(cfg->flog, "%s:\t%d ms\n", T_("transfer complete"), GetTimeMillis() - tic);
                fflush(cfg->flog);

                /**
                 * If double-precision is used for output, we do not need two buffers; however, by default, we use
                 * single-precision output, we need to copy and accumulate two separate floating-point buffers
                 * to minimize round-off errors near the source
                 */
                if (rffw) {
                    /** RF forward / rfmus: 4-quarter layout [Re, Re_db, Im, Im_db] */
                    for (i = 0; i < fieldlen; i++) {
                        field[i] = rawfield[i] + rawfield[i + fieldlen]; /**< Re = primary + double-buf */
                    }

                    rfimag = (OutputType*)malloc(fieldlen * sizeof(OutputType));

                    for (i = 0; i < fieldlen; i++) {
                        rfimag[i] = rawfield[i + 2 * fieldlen] + rawfield[i + 3 * fieldlen]; /**< Im = primary + double-buf */
                    }
                } else {
                    for (i = 0; i < fieldlen; i++) {
                        field[i] = rawfield[i];
#ifndef USE_DOUBLE

                        if (cfg->outputtype != otRF && cfg->outputtype != otRFmus) {
                            field[i] += rawfield[i + fieldlen];
                        }

#endif
                    }

                    if ((cfg->outputtype == otRF || cfg->outputtype == otRFmus) && cfg->omega > 0.f && SHADOWCOUNT == 2) {
                        rfimag = (OutputType*)malloc(fieldlen * sizeof(OutputType));
                        memcpy(rfimag, rawfield + fieldlen, fieldlen * sizeof(OutputType));
                    }
                }

                free(rawfield);

                /**
                 * If respin is used, each repeatition is accumulated to the 2nd half of the buffer
                 */
                if (ABS(cfg->respin) > 1) {
                    for (i = 0; i < fieldlen; i++) { //accumulate field, can be done in the GPU
                        field[fieldlen + i] += field[i];
                    }
                }
            }
        } /** Here is the end of the inner-loop (respin) */

        #pragma omp critical

        if (cfg->runtime < toc) {
            cfg->runtime = toc;
        }

        /**
         * If respin is used, copy the accumulated buffer in the 2nd half to the first half
         */
        if (ABS(cfg->respin) > 1) { //copy the accumulated fields back
            memcpy(field, field + fieldlen, sizeof(float)*fieldlen);
        }

        CUDA_ASSERT(cudaMemcpy(energy, genergy, sizeof(float) * (gpu[gpuid].autothread << 1), cudaMemcpyDeviceToHost));
        #pragma omp critical
        {
            /**
            * Retrieve accumulated total launched and residual energy from each thread
             */
            for (i = 0; i < gpu[gpuid].autothread; i++) {
                cfg->energyesc += energy[i << 1];
                cfg->energytot += energy[(i << 1) + 1];
            }

            for (i = 0; i < gpu[gpuid].autothread; i++) {
                cfg->energyabs += Plen0[i].z;    // the accumulative absorpted energy near the source
            }
        }

        /**
         * For MATLAB mex file, the data is copied to a pre-allocated buffer \c cfg->export* as a return variable
         */
        if (cfg->exportfield) {
            size_t i;

            for (i = 0; i < fieldlen; i++)
                #pragma omp atomic
                cfg->exportfield[i] += field[i];

            if (rfimag) {
                for (i = 0; i < fieldlen; i++)
                    #pragma omp atomic
                    cfg->exportfield[i + fieldlen] += rfimag[i];
            }

            free(rfimag);
            rfimag = NULL;
        }

        if (param.twin1 < cfg->tend) {
            CUDA_ASSERT(cudaMemset(genergy, 0, sizeof(float) * (gpu[gpuid].autothread << 1)));
        }
    } /** Here is the end of the outer-loop, over time-gate groups */

    #pragma omp barrier

    /**
     * Let the master thread to deal with the normalization and file IO
     * First, if multi-pattern simulation, i.e. photon sharing, is used, we normalize each pattern first
     */
    #pragma omp master
    {
        if (cfg->issave2pt && (cfg->srctype == MCX_SRC_PATTERN || cfg->srctype == MCX_SRC_PATTERN3D) && cfg->srcnum > 1) { // post-processing only for multi-srcpattern
            srcpw = (float*)calloc(cfg->srcnum, sizeof(float));
            energytot = (float*)calloc(cfg->srcnum, sizeof(float));
            energyabs = (float*)calloc(cfg->srcnum, sizeof(float));
            int psize = (int)cfg->srcparam1.w * (int)cfg->srcparam2.w;

            if (cfg->srctype == MCX_SRC_PATTERN3D) {
                psize = (int)cfg->srcparam1.x * (int)cfg->srcparam1.y * (int)cfg->srcparam1.z;
            }

            for (i = 0; i < int(cfg->srcnum); i++) {
                float kahanc = 0.f;

                for (iter = 0; iter < psize; iter++) {
                    mcx_kahanSum(&srcpw[i], &kahanc, cfg->srcpattern[iter * cfg->srcnum + i]);
                }

                energytot[i] = cfg->nphoton * srcpw[i] / (float)psize;
                kahanc = 0.f;

                if (cfg->outputtype == otEnergy) {
                    size_t j, fieldlenPsrc = fieldlen / cfg->srcnum;

                    for (j = 0; j < fieldlenPsrc; j++) {
                        mcx_kahanSum(&energyabs[i], &kahanc, cfg->exportfield[j * cfg->srcnum + i]);
                    }
                } else {
                    size_t j;

                    for (iter = 0; iter < (int)gpu[gpuid].maxgate; iter++)
                        for (j = 0; j < dimlen.z; j++) {
                            mcx_kahanSum(&energyabs[i], &kahanc, cfg->exportfield[iter * dimxyz + (j * cfg->srcnum + i)]*mcx_updatemua((uint)cfg->vol[j], cfg));
                        }
                }
            }
        }

        /**
         * Now we normalize the fluence so that the default output is fluence rate in joule/(s*mm^2)
         * generated by a unitary source (1 joule total).
         *
         * The raw output directly from GPU is the accumulated energy-loss per photon moving step
         * in joule when cfg.outputtype='fluence', or energy-loss multiplied by mua (1/mm) per voxel
         * (joule/mm) when cfg.outputtype='flux' (default).
         */
        if (cfg->issave2pt && cfg->isnormalized) {
            float* scale = (float*)calloc(cfg->srcnum, sizeof(float));
            scale[0] = 1.f;
            int isnormalized = 0;
            MCX_FPRINTF(cfg->flog, "%s\t", T_("normalizing raw data ..."));
            cfg->energyabs += cfg->energytot - cfg->energyesc;

            /**
             * If output is flux (J/(s*mm^2), default), raw data (joule*mm) is multiplied by (1/(Nphoton*Vvox*dt))
             * If output is fluence (J/mm^2), raw data (joule*mm) is multiplied by (1/(Nphoton*Vvox))
             */
            if (cfg->outputtype == otFlux || cfg->outputtype == otFluence || MCX_IS_ADJOINT_TYPE(cfg->outputtype) || (cfg->omega > 0.f && cfg->seed != SEED_FROM_FILE)) {
                scale[0] = cfg->unitinmm / (cfg->energytot * Vvox * cfg->tstep); /* Vvox (in mm^3 already) * (Tstep) * (Eabsorp/U) */

                if (cfg->outputtype == otFluence || MCX_IS_ADJOINT_TYPE(cfg->outputtype)) {
                    scale[0] *= cfg->tstep; /**< adjoint fields normalized as fluence (flux*tstep) so kernel sum gives total fluence */
                }

                /* RF forward: normalize as flux rate (same as otFlux), user applies *tstep for fluence */
            } else if (cfg->outputtype == otEnergy || cfg->outputtype == otL) { /** If output is energy (joule), raw data is simply multiplied by 1/Nphoton */
                scale[0] = 1.f / cfg->energytot;
            } else if (cfg->outputtype == otJacobian || cfg->outputtype == otWP || cfg->outputtype == otDCS || cfg->outputtype == otRF || cfg->outputtype == otRFmus || cfg->outputtype == otWLTOF || cfg->outputtype == otWPTOF) {
                /**
                 * \c isvoxelunit flags the replay outputs whose raw data carries a length in voxel unit and
                 * thus needs a single \c cfg->unitinmm scaling: either an accumulated path length
                 * (jacobian/rf/wltof), or the 1/mus divided inside the kernel in SVMC mode (wp/wptof/rfmus),
                 * as \c cfg->prop is pre-scaled by unitinmm in mcx_prep(). Voxel-based wp/wptof/dcs/rfmus
                 * accumulate unitless scattering counts and must not be scaled.
                 */
                int isvoxelunit = (cfg->outputtype == otJacobian || cfg->outputtype == otRF || cfg->outputtype == otWLTOF) ||
                                  (cfg->mediabyte == MEDIA_2LABEL_SPLIT && (cfg->outputtype == otWP || cfg->outputtype == otWPTOF || cfg->outputtype == otRFmus));

                /**
                 * \c unitscale gathers the constant unit conversions the replay outputs need: the voxel
                 * unit above, and for wltof/wptof the time-of-flight, which the kernel accumulates in
                 * nanoseconds rather than seconds. In seconds those deposits are ~1e-9 of weight scale,
                 * so they never reach MAX_ACCUM and the double-buffer never drains; in nanoseconds they
                 * sit near the weight-scale deposits the buffer was tuned for.
                 */
                float unitscale = ((isvoxelunit) ? cfg->unitinmm : 1.f) *
                                  ((cfg->outputtype == otWLTOF || cfg->outputtype == otWPTOF) ? 1e-9f : 1.f);

                if (cfg->seed == SEED_FROM_FILE && cfg->replaydet == -1) {
                    int detid;

                    for (detid = 1; detid <= (int)cfg->detnum; detid++) {
                        if (cfg->isnormalized != 2) {
                            scale[0] = 0.f; // the cfg->normalizer and cfg.his.normalizer are inaccurate in this case, but this is ok

                            for (size_t i = 0; i < cfg->nphoton; i++)
                                if ((cfg->replay.detid[i] & 0xFFFF) == detid) {
                                    scale[0] += cfg->replay.weight[i];
                                }

                            if (scale[0] > 0.f) {
                                scale[0] = unitscale / scale[0];
                            }
                        } else {
                            scale[0] = unitscale;
                        }

                        MCX_FPRINTF(cfg->flog, "%s %d alpha=%f\n", T_("normalization factor for detector"), detid, scale[0]);
                        fflush(cfg->flog);
                        mcx_normalize(cfg->exportfield + (detid - 1)*dimxyz * gpu[gpuid].maxgate, scale[0], dimxyz * gpu[gpuid].maxgate, 0, 1);

                        if (cfg->outputtype == otRF || cfg->outputtype == otRFmus) {
                            mcx_normalize(cfg->exportfield + fieldlen + (detid - 1)*dimxyz * gpu[gpuid].maxgate, scale[0], dimxyz * gpu[gpuid].maxgate, 0, 1);
                        }
                    }

                    isnormalized = 1;
                } else {
                    if (cfg->isnormalized != 2) {
                        scale[0] = 0.f;

                        for (size_t i = 0; i < cfg->nphoton; i++) {
                            scale[0] += cfg->replay.weight[i];
                        }

                        if (scale[0] > 0.f) {
                            scale[0] = unitscale / scale[0];
                        }
                    } else {
                        scale[0] = unitscale;
                    }

                    MCX_FPRINTF(cfg->flog, "%s %d alpha=%f\n", T_("normalization factor for detector"), cfg->replaydet, scale[0]);
                    fflush(cfg->flog);
                }
            }

            /**
             * In photon sharing mode, where multiple pattern sources are simulated, each solution is normalized separately
             */
            if ((cfg->srctype == MCX_SRC_PATTERN || cfg->srctype == MCX_SRC_PATTERN3D) && cfg->srcnum > 1) { // post-processing only for multi-srcpattern
                float scaleref = scale[0];
                int psize = (int)cfg->srcparam1.w * (int)cfg->srcparam2.w;

                if (cfg->srctype == MCX_SRC_PATTERN3D) {
                    psize = (int)cfg->srcparam1.x * (int)cfg->srcparam1.y * (int)cfg->srcparam1.z;
                }

                for (i = 0; i < int(cfg->srcnum); i++) {
                    scale[i] = psize / srcpw[i] * scaleref;
                }
            }

            if (cfg->extrasrclen && cfg->srcid < 0) { // when multiple sources are simulated, the total photons are evenly divided
                scale[0] *= mcx_fieldslots(cfg);
            }

            cfg->normalizer = scale[0];
            cfg->his.normalizer = scale[0];

            if (!isnormalized) {
                for (i = 0; i < (int)cfg->srcnum; i++) {
                    MCX_FPRINTF(cfg->flog, "%s %d, %s alpha=%f\n", T_("source"), (i + 1), T_("normalization factor"), scale[i]);
                    fflush(cfg->flog);
                    mcx_normalize(cfg->exportfield, scale[i], fieldlen / cfg->srcnum * ((cfg->outputtype == otRF || cfg->outputtype == otRFmus || (cfg->omega > 0.f && cfg->seed != SEED_FROM_FILE) ? 1 : 0) + 1), i, cfg->srcnum);
                }
            }

            free(scale);
            MCX_FPRINTF(cfg->flog, "%s : %d ms\n", T_("data normalization complete"), GetTimeMillis() - tic);
        } else if (cfg->issave2pt && (cfg->outputtype == otWLTOF || cfg->outputtype == otWPTOF) && cfg->exportfield) {
            /**
             * Unnormalized wltof/wptof output: the kernel accumulates the time-of-flight in
             * nanoseconds (see unitscale above) only so that the double-buffer engages; that is an
             * internal precision measure, not a change of unit, so it is undone here too and the
             * raw output stays in seconds, as with normalization, mcxdettime() and before 585f607.
             */
            mcx_normalize(cfg->exportfield, 1e-9f, fieldlen, 0, 1);
        }

        /**
         * In adjoint mode: compute the adjoint (Jacobian) output.
         *   otAdjoint:         J_mua(s,d)[vox] = -φ_src · φ_det * dV  (point product)
         *   otAdjointDcoeff:   J_D(s,d)[vox]   =  ∇φ_src · ∇φ_det * unitinmm
         *   otAdjointMus:      J_mus = J_D * 3*D²*(1-g) per voxel
         *   otAdjointMusp:     J_musp= J_D * 3*D²       per voxel
         *   otAdjointMuaD:     [J_mua, J_D]   paired output, size [Nx,Ny,Nz,Nch,2]
         *   otAdjointMuaMusp:  [J_mua, J_musp] paired output, size [Nx,Ny,Nz,Nch,2]
         * Nch is Ns*Nd (all source-detector pairs, detector index varying the fastest), or the
         * number of rows of cfg.sdmap/Optode.SDMap, which lists the channels to compute.
         * Runs after normalization; for RF adjoint (omega>0) the complex fields are used.
         */
        if (cfg->issave2pt && MCX_IS_ADJOINT_TYPE(cfg->outputtype) && cfg->exportfield) {
            int isrf = (cfg->omega > 0.f && cfg->seed != SEED_FROM_FILE) ? 1 : 0;
            int isdual = MCX_IS_DUAL_ADJOINT_TYPE(cfg->outputtype);
            unsigned int Ns = cfg->extrasrclen + 1 - cfg->detnum; /**< count of original sources */
            unsigned int nch = mcx_jacchannels(cfg); /**< count of Jacobian channels (source-detector pairs) */
            unsigned int pure_voxels = (unsigned int)dimlen.z; /**< Nx*Ny*Nz, without multi-source multiplier */
            size_t adjointlen = (size_t)pure_voxels * nch;
            size_t single_exportlen = adjointlen * (isrf ? 2 : 1);
            size_t exportlen = single_exportlen * (isdual ? 2 : 1);
            OutputType* gfield_tmp = NULL;
            float* gadjoint_tmp = NULL;
            float* gadjoint_mua = NULL;  /**< first Jacobian (mua) for dual output */
            unsigned int* gsdmap = NULL; /**< (source, detector) pair of each channel */
            unsigned int* hsdmap = mcx_getsdmap(cfg);

            /** with cfg.sdmap, the field only stores the slots in srcslots: address the channels by their field slots */
            if (srcslots) {
                for (unsigned int c = 0; c < 2 * nch; c++) {
                    unsigned int slot = ((c & 1) ? Ns : 0) + hsdmap[c] + 1, k = 0;

                    while (k + 1 < nsrcslot && srcslots[k] != slot) {
                        k++;
                    }

                    hsdmap[c] = k;
                }

                Ns = 0;
            }

            CUDA_ASSERT(cudaMalloc((void**)&gsdmap, sizeof(unsigned int) * 2 * (nch > 0 ? nch : 1)));
            CUDA_ASSERT(cudaMemcpy(gsdmap, hsdmap, sizeof(unsigned int) * 2 * nch, cudaMemcpyHostToDevice));
            free(hsdmap);

            /** Upload the merged (shadow-summed) exportfield to the GPU */
            CUDA_ASSERT(cudaMalloc((void**)&gfield_tmp, sizeof(OutputType) * fieldlen * (isrf ? 2 : 1)));
            CUDA_ASSERT(cudaMemcpy(gfield_tmp, cfg->exportfield, sizeof(float) * fieldlen * (isrf ? 2 : 1), cudaMemcpyHostToDevice));

            unsigned int adjblocksize = 256;
            unsigned int adjgridsize = (pure_voxels + adjblocksize - 1) / adjblocksize;

            if (isdual) {
                /** Dual output: run mua kernel first, then the D-coeff kernel, interleave results */
                CUDA_ASSERT(cudaMalloc((void**)&gadjoint_mua, sizeof(float) * single_exportlen));
                CUDA_ASSERT(cudaMemset(gadjoint_mua, 0, sizeof(float) * single_exportlen));
                CUDA_ASSERT(cudaMalloc((void**)&gadjoint_tmp, sizeof(float) * single_exportlen));
                CUDA_ASSERT(cudaMemset(gadjoint_tmp, 0, sizeof(float) * single_exportlen));

                mcx_adjoint_kernel <<< adjgridsize, adjblocksize>>>(
                    gfield_tmp,
                    isrf ? gfield_tmp + fieldlen : NULL,
                    gadjoint_mua, pure_voxels, gpu[gpuid].maxgate, Ns, gsdmap, nch);

                mcx_adjoint_dcoeff_kernel <<< adjgridsize, adjblocksize>>>(
                    gfield_tmp,
                    isrf ? gfield_tmp + fieldlen : NULL,
                    gadjoint_tmp, pure_voxels, gpu[gpuid].maxgate, Ns, gsdmap, nch,
                    cfg->dim.x, cfg->dim.y);
            } else {
                CUDA_ASSERT(cudaMalloc((void**)&gadjoint_tmp, sizeof(float) * single_exportlen));
                CUDA_ASSERT(cudaMemset(gadjoint_tmp, 0, sizeof(float) * single_exportlen));

                if (cfg->outputtype == otAdjoint) {
                    /** mua Jacobian: point-product of CW fluences */
                    mcx_adjoint_kernel <<< adjgridsize, adjblocksize>>>(
                        gfield_tmp,
                        isrf ? gfield_tmp + fieldlen : NULL,
                        gadjoint_tmp, pure_voxels, gpu[gpuid].maxgate, Ns, gsdmap, nch);
                } else {
                    /** D/mus/musp Jacobian: dot-product of fluence gradients (in voxel units) */
                    mcx_adjoint_dcoeff_kernel <<< adjgridsize, adjblocksize>>>(
                        gfield_tmp,
                        isrf ? gfield_tmp + fieldlen : NULL,
                        gadjoint_tmp, pure_voxels, gpu[gpuid].maxgate, Ns, gsdmap, nch,
                        cfg->dim.x, cfg->dim.y);
                }
            }

            CUDA_ASSERT(cudaGetLastError());
            CUDA_ASSERT(cudaDeviceSynchronize());
            CUDA_ASSERT(cudaFree(gfield_tmp));
            CUDA_ASSERT(cudaFree(gsdmap));

            if (isdual) {
                /**
                 * Build dual-output exportfield layout (fielddim[4]=2):
                 *   CW:  [J_mua (adjointlen), J_second (adjointlen)]
                 *   RF:  [Re(J_mua)(adjointlen), Re(J_second)(adjointlen),
                 *          Im(J_mua)(adjointlen), Im(J_second)(adjointlen)]
                 * This layout lets the existing MATLAB/Python complex conversion produce
                 * a [Nx,Ny,Nz,Nch,2] complex array where [:,:,:,:,1]=J_mua, [:,:,:,:,2]=J_second.
                 */
                float* hmua    = (float*)malloc(single_exportlen * sizeof(float));
                float* hsecond = (float*)malloc(single_exportlen * sizeof(float));
                CUDA_ASSERT(cudaMemcpy(hmua, gadjoint_mua, single_exportlen * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_ASSERT(cudaMemcpy(hsecond, gadjoint_tmp, single_exportlen * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_ASSERT(cudaFree(gadjoint_mua));
                CUDA_ASSERT(cudaFree(gadjoint_tmp));

                /** Scale J_mua: -Vvox */
                for (size_t k = 0; k < single_exportlen; k++) {
                    hmua[k] *= -Vvox;
                }

                /** Scale J_D: -unitinmm, then optionally apply musp per-voxel factor */
                for (size_t k = 0; k < single_exportlen; k++) {
                    hsecond[k] *= -cfg->unitinmm;
                }

                if (cfg->outputtype == otAdjointMuaMusp) {
                    for (size_t vox = 0; vox < (size_t)pure_voxels; vox++) {
                        unsigned int medid = cfg->vol[vox] & 0xFF;
                        float opscale = 0.f;

                        if (medid < cfg->medianum) {
                            float mus   = cfg->prop[medid].mus;
                            float onemg = 1.f - cfg->prop[medid].g;

                            if (mus > 0.f && onemg > 0.f) {
                                /** adjoint_musp: J_D * 3*D^2 = J_D / (3*(1-g)^2*mus^2) */
                                opscale = 1.f / (3.f * onemg * onemg * mus * mus);
                            }
                        }

                        for (unsigned int sd = 0; sd < nch; sd++) {
                            hsecond[vox + (size_t)sd * pure_voxels] *= opscale;

                            if (isrf) {
                                hsecond[vox + (size_t)sd * pure_voxels + adjointlen] *= opscale;
                            }
                        }
                    }
                }

                /** Allocate separate Jacobian buffer; exportfield retains the normalized forward fluence */
                if (cfg->exportjacob) {
                    free(cfg->exportjacob);
                }

                cfg->exportjacob = (float*)malloc(sizeof(float) * exportlen);

                if (!isrf) {
                    memcpy(cfg->exportjacob,               hmua,    adjointlen * sizeof(float));
                    memcpy(cfg->exportjacob + adjointlen,  hsecond, adjointlen * sizeof(float));
                } else {
                    memcpy(cfg->exportjacob,                   hmua,                adjointlen * sizeof(float));
                    memcpy(cfg->exportjacob + adjointlen,      hsecond,             adjointlen * sizeof(float));
                    memcpy(cfg->exportjacob + 2 * adjointlen,  hmua + adjointlen,   adjointlen * sizeof(float));
                    memcpy(cfg->exportjacob + 3 * adjointlen,  hsecond + adjointlen, adjointlen * sizeof(float));
                }

                free(hmua);
                free(hsecond);
            } else {
                /** Single output: download result, scale, apply per-voxel factor */
                if (cfg->exportjacob) {
                    free(cfg->exportjacob);
                }

                cfg->exportjacob = (float*)malloc(sizeof(float) * single_exportlen);
                CUDA_ASSERT(cudaMemcpy(cfg->exportjacob, gadjoint_tmp, sizeof(float) * single_exportlen, cudaMemcpyDeviceToHost));
                CUDA_ASSERT(cudaFree(gadjoint_tmp));

                /**
                 * Scale the adjoint output:
                 *   otAdjoint:            scale = -Vvox = -unitinmm^3
                 *   otAdjointDcoeff/Mus/Musp: scale = -unitinmm
                 */
                float adj_scale = (cfg->outputtype == otAdjoint) ? -Vvox : -cfg->unitinmm;

                for (size_t k = 0; k < single_exportlen; k++) {
                    cfg->exportjacob[k] *= adj_scale;
                }

                /** For mus/musp: additionally multiply each voxel by the optical-property-derived factor */
                if (cfg->outputtype == otAdjointMus || cfg->outputtype == otAdjointMusp) {
                    for (size_t vox = 0; vox < (size_t)pure_voxels; vox++) {
                        unsigned int medid = cfg->vol[vox] & 0xFF;
                        float opscale = 0.f;

                        if (medid < cfg->medianum) {
                            float mus   = cfg->prop[medid].mus;
                            float onemg = 1.f - cfg->prop[medid].g;

                            if (mus > 0.f && onemg > 0.f) {
                                /** D = 1/(3*(1-g)*mus).  adjoint_mus:  J * 3*D^2*(1-g) = J / (3*(1-g)*mus^2)
                                 *                         adjoint_musp: J * 3*D^2        = J / (3*(1-g)^2*mus^2) */
                                opscale = (cfg->outputtype == otAdjointMus)
                                          ? 1.f / (3.f * onemg * mus * mus)
                                          : 1.f / (3.f * onemg * onemg * mus * mus);
                            }
                        }

                        for (unsigned int sd = 0; sd < nch; sd++) {
                            cfg->exportjacob[vox + (size_t)sd * pure_voxels] *= opscale;

                            if (isrf) {
                                cfg->exportjacob[vox + (size_t)sd * pure_voxels + adjointlen] *= opscale;
                            }
                        }
                    }
                }
            }

            MCX_FPRINTF(cfg->flog, "%s : %d ms\n", T_("adjoint Jacobian computation complete"), GetTimeMillis() - tic);
        }

        /**
         * If not running as a mex file, we need to save volumetric output data, if enabled, as
         * a file, with suffix specifed by cfg.outputformat (mc2, nii, jnii, or bnii)
         */

#ifndef MCX_CONTAINER

        if (cfg->issave2pt && cfg->parentid == mpStandalone) {
            MCX_FPRINTF(cfg->flog, "%s ... \t", T_("saving data to file"));

            /* the adjoint modes save the Jacobians, whose dimensions mcx_savedata uses, rather
               than the forward fluence of each source/detector slot kept in exportfield */
            if (MCX_IS_ADJOINT_TYPE(cfg->outputtype) && cfg->exportjacob && cfg->seed != SEED_FROM_FILE && cfg->detdir != NULL) {
                size_t jacoblen = (size_t)dimxyz * mcx_jacchannels(cfg)
                                  * (MCX_IS_DUAL_ADJOINT_TYPE(cfg->outputtype) ? 2 : 1) * ((cfg->omega > 0.f) ? 2 : 1);
                mcx_savedata(cfg->exportjacob, jacoblen, cfg);
            } else {
                mcx_savedata(cfg->exportfield, fieldlen, cfg);
            }

            MCX_FPRINTF(cfg->flog, "%s : %d ms\n\n", T_("saving data complete"), GetTimeMillis() - tic);
            fflush(cfg->flog);
        }

#endif

        /**
         * If not running as a mex file, we need to save detected photon data, if enabled, as
         * a file, either as a .mch file, or a .jdt/.jdb file
         */
#ifndef MCX_CONTAINER

        if (cfg->issavedet && cfg->parentid == mpStandalone && cfg->exportdetected && cfg->detectedcount > 0) {
            cfg->his.unitinmm = cfg->unitinmm;
            cfg->his.savedphoton = cfg->detectedcount;
            cfg->his.totalphoton = cfg->nphoton;

            if (cfg->issaveseed) {
                cfg->his.seedbyte = sizeof(RandType) * RAND_BUF_LEN;
            }

            cfg->his.detected = cfg->detectedcount;
            mcx_savedetphoton(cfg->exportdetected, cfg->seeddata, cfg->detectedcount, 0, cfg);
        }

#endif

        /**
         * If not running as a mex file, we need to save photon trajectory data, if enabled, as
         * a file, either as a .mct file, or a .jdt/.jdb file
         */
#ifndef MCX_CONTAINER

        if ((cfg->debuglevel & (MCX_DEBUG_MOVE | MCX_DEBUG_MOVE_ONLY)) && cfg->parentid == mpStandalone && cfg->exportdebugdata) {
            cfg->his.colcount = debuglen;
            cfg->his.savedphoton = cfg->debugdatalen;
            cfg->his.totalphoton = cfg->nphoton;
            cfg->his.detected = 0;
            mcx_savedetphoton(cfg->exportdebugdata, NULL, cfg->debugdatalen, 0, cfg);
        }

#endif
    }
    #pragma omp barrier
    /**
     * Copying GPU photon states back to host as Ppos, Pdir and Plen for debugging purpose is depreciated
     */
    CUDA_ASSERT(cudaMemcpy(Ppos,  gPpos, sizeof(float4)*gpu[gpuid].autothread, cudaMemcpyDeviceToHost));
    CUDA_ASSERT(cudaMemcpy(Pdir,  gPdir, sizeof(float4)*gpu[gpuid].autothread, cudaMemcpyDeviceToHost));
    CUDA_ASSERT(cudaMemcpy(Plen,  gPlen, sizeof(float4)*gpu[gpuid].autothread, cudaMemcpyDeviceToHost));

    if (cfg->seed != SEED_FROM_FILE) {
        CUDA_ASSERT(cudaMemcpy(Pseed, gPseed, sizeof(RandType)*gpu[gpuid].autothread * RAND_BUF_LEN,   cudaMemcpyDeviceToHost));
    } else {
        CUDA_ASSERT(cudaMemcpy(Pseed, gPseed, sizeof(RandType)*cfg->nphoton * RAND_BUF_LEN,   cudaMemcpyDeviceToHost));
    }

    CUDA_ASSERT(cudaMemcpy(energy, genergy, sizeof(float) * (gpu[gpuid].autothread << 1), cudaMemcpyDeviceToHost));

    #pragma omp master
    {
        printnum = (gpu[gpuid].autothread < (int)cfg->printnum) ? gpu[gpuid].autothread : cfg->printnum;

        for (i = 0; i < (int)printnum; i++) {
            MCX_FPRINTF(cfg->flog, "% 4d[A% f % f % f]C%3d J%5d W% 8f(P%.13f %.13f %.13f)T% 5.3e L% 5.3f %.0f\n", i,
                        Pdir[i].x, Pdir[i].y, Pdir[i].z, (int)Plen[i].w, (int)Pdir[i].w, Ppos[i].w,
                        Ppos[i].x, Ppos[i].y, Ppos[i].z, Plen[i].y, Plen[i].x, (float)Pseed[i]);
        }

        /**
         * Report simulation summary, total energy here equals total simulated photons+unfinished photons for all threads
         */
        MCX_FPRINTF(cfg->flog, "%s %.0f %s (%.0f) with %d threads (repeat x%d)\n%s: " S_BOLD "" S_BLUE "%.2f photon/ms\n" S_RESET,
                    T_("simulated"), (double)cfg->nphoton * ((cfg->respin > 1) ? (cfg->respin) : 1), T_("photons"), (double)cfg->nphoton * ((cfg->respin > 1) ? (cfg->respin) : 1),
                    gpu[gpuid].autothread, ABS(cfg->respin), T_("MCX simulation speed"),
                    ((cfg->issavedet == FILL_MAXDETPHOTON) ? cfg->energytot : ((double)cfg->nphoton * ((cfg->respin > 1) ? (cfg->respin) : 1))) / max(1, cfg->runtime));
        fflush(cfg->flog);

        if (cfg->issave2pt && (cfg->srctype == MCX_SRC_PATTERN || cfg->srctype == MCX_SRC_PATTERN3D) && cfg->srcnum > 1) {
            for (i = 0; i < (int)cfg->srcnum; i++) {
                MCX_FPRINTF(cfg->flog, "source #%d %s: %.2f\t%s: " S_BOLD "" S_BLUE "%5.5f%%" S_RESET"\n(%s)\n",
                            i + 1, T_("total simulated energy"), energytot[i], T_("absorbed"), energyabs[i] / energytot[i] * 100.f,
                            T_("loss due to initial specular reflection is excluded in the total"));
                fflush(cfg->flog);
            }
        } else {
            MCX_FPRINTF(cfg->flog, "%s: %.2f\t%s: " S_BOLD "" S_BLUE "%5.5f%%" S_RESET"\n(%s)\n",
                        T_("total simulated energy"), cfg->energytot, T_("absorbed"), (cfg->energytot - cfg->energyesc) / cfg->energytot * 100.f,
                        T_("loss due to initial specular reflection is excluded in the total"));
            fflush(cfg->flog);
            fflush(cfg->flog);
        }

        cfg->energyabs = cfg->energytot - cfg->energyesc;
    }
    #pragma omp barrier

    /**
     * Simulation is complete, now we need clear up all GPU memory buffers
     */
    CUDA_ASSERT(cudaFree(gmedia));
    CUDA_ASSERT(cudaFree(gfield));
    CUDA_ASSERT(cudaFree(gPpos));
    CUDA_ASSERT(cudaFree(gPdir));
    CUDA_ASSERT(cudaFree(gPlen));
    CUDA_ASSERT(cudaFree(gPseed));
    CUDA_ASSERT(cudaFree(genergy));
    CUDA_ASSERT(cudaFree(gPdet));
    CUDA_ASSERT(cudaFree(gdetected));

    if (cfg->nphase) {
        CUDA_ASSERT(cudaFree(ginvcdf));
    }

    if (cfg->nangle) {
        CUDA_ASSERT(cudaFree(gangleinvcdf));
    }

    if (cfg->polmedianum) {
        CUDA_ASSERT(cudaFree(gsmatrix));
    }

    if (cfg->debuglevel & (MCX_DEBUG_MOVE | MCX_DEBUG_MOVE_ONLY)) {
        CUDA_ASSERT(cudaFree(gdebugdata));
    }

    if (cfg->issaveseed) {
        CUDA_ASSERT(cudaFree(gseeddata));
        free(seeddata);
    }

    if (cfg->seed == SEED_FROM_FILE) {
        if (cfg->replay.weight) {
            CUDA_ASSERT(cudaFree(greplayw));
        }

        if (cfg->replay.tof) {
            CUDA_ASSERT(cudaFree(greplaytof));
        }

        if (cfg->replay.detid) {
            CUDA_ASSERT(cudaFree(greplaydetid));
        }
    }

    /**
     * The below call in theory is not needed, but it ensures the device is freed for other programs, especially on Windows
     */
#ifndef MCX_DISABLE_CUDA_DEVICE_RESET
    CUDA_ASSERT(cudaDeviceReset());
#endif

    /**
     * Lastly, free all host buffers, the simulation is complete.
     */
    free(Ppos);
    free(Pdir);
    free(Plen);
    free(Plen0);
    free(Pseed);
    free(Pdet);
    free(energy);
    free(field);
    free(srcpw);
    free(srcslots);
    free(slotsrc);
    free(slotdet);

    if (energytot) {
        free(energytot);
    }

    if (energyabs) {
        free(energyabs);
    }

}
