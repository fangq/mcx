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
\file    mcx_utils.h

@brief   MCX configuration header
*******************************************************************************/

#ifndef _MCEXTREME_UTILITIES_H
#define _MCEXTREME_UTILITIES_H

#include <stdio.h>
#include "mcx_vector_types.h"
#include "float.h"
#include "nifti1.h"

#ifdef _OPENMP                      ///< use multi-threading for running simulation on multiple GPUs
    #include <omp.h>
#endif

#define EPS                FLT_EPSILON                   /**< round-off limit */
#define VERY_BIG           (1.f/FLT_EPSILON)             /**< a big number */

#define MAX_FULL_PATH       2048                         /**< max characters in a full file name string */
#define MAX_PATH_LENGTH     1024                         /**< max characters in a full file name string */
#define MAX_SESSION_LENGTH  256                          /**< max session name length */
#define MAX_DEVICE          256                          /**< max number of GPUs to be used */
#define MAX_LANG_ID         32                           /**< max number of characters in the language code */

#define MCX_CUDA_ERROR_LAUNCH_FAILED    719              /**< CUDA kernel launch error code */

#ifndef MCX_CUDA_ARCH
    #define MCX_CUDA_ARCH       100                      /**< fallback CUDA version */
#endif

#define MCX_ERROR(id,msg)   mcx_error(id,msg,__FILE__,__LINE__)  /**< macro for error handling */
#define MIN(a,b)           ((a)<(b)?(a):(b))             /**< macro to get the min values of two numbers */
#define MAX(a,b)           ((a)>(b)?(a):(b))             /**< macro to get the max values of two numbers */

typedef unsigned int   uint;                             /**< use uint for unsigned int */
typedef unsigned short ushort;                           /**< use ushort for unsigned short */

enum TZipMethod {zmZlib, zmGzip, zmBase64, zmLzip, zmLzma, zmLz4, zmLz4hc};  /**< -Z methods, in the order of zipformat[] */

enum TOutputType {otFlux, otFluence, otEnergy, otJacobian, otWP, otDCS, otRF, otL, otRFmus, otWLTOF, otWPTOF, otAdjoint,
                  otAdjointDcoeff, otAdjointMus, otAdjointMusp, otAdjointMuaD, otAdjointMuaMusp
                 };   /**< types of output */
#define MCX_IS_ADJOINT_TYPE(t)      ((int)(t) >= (int)otAdjoint)      /**< true for all adjoint-family output types */
#define MCX_IS_DUAL_ADJOINT_TYPE(t) ((int)(t) >= (int)otAdjointMuaD)  /**< true for dual-Jacobian output types */
enum TMCXParent  {mpStandalone, mpMATLAB, mpPython};                   /**< whether MCX is run in binary or mex mode */
enum TOutputFormat {ofMC2, ofNifti, ofAnalyze, ofUBJSON, ofTX3, ofJNifti, ofBJNifti};           /**< output data format */
enum TBoundary {bcUnknown, bcReflect, bcAbsorb, bcMirror, bcCyclic};            /**< boundary conditions */
enum TBJData {JDB_mixed, JDB_nulltype, JDB_noop, JDB_true, JDB_false,
              JDB_char, JDB_string, JDB_hp, JDB_int8, JDB_uint8, JDB_int16, JDB_uint16, JDB_int32, JDB_uint32,
              JDB_int64, JDB_uint64, JDB_half, JDB_single, JDB_double, JDB_array, JDB_object, JDB_numtypes
             };

/**
 * The structure to store optical properties
 * Four relevant optical properties are needed
 */
typedef struct MCXMedium {
    float mua;                     /**< absorption coefficient (in 1/mm) */
    float mus;                     /**< scattering coefficient (in 1/mm) */
    float g;                       /**< anisotropy factor g: -1 to 1 */
    float n;                       /**< refractive index */
} Medium;

/**
 * The stucture to store medium parameters for
 * polarized photon simulations.
 */
typedef struct MCXPolarizeMedium {
    float mua;                     /**< background medium absorption coefficient (in 1/mm) */
    float r;                       /**< spherical particle radius (in micron) */
    float rho;                     /**< particle volume density (in 1/micron^3) */
    float nsph;                    /**< particle refractive index */
    float nmed;                    /**< background medium refrative index */
} POLMedium;

typedef struct  MCXExtraSource {
    float4 srcpos;                    /**< initial position vector + initial weight */
    float4 srcdir;                    /**< initial directon vector + focal length */
    float4 srcparam1;                 /**< source parameters set 1 */
    float4 srcparam2;                 /**< source parameters set 2 */
} ExtraSrc;


/**
 * Header data structure in .mch/.mct files to store detected photon data
 * This header has a total of 256 bytes
 */

typedef struct MCXHistoryHeader {
    char magic[4];                 /**< magic bits= 'M','C','X','H' */
    unsigned int  version;         /**< version of the mch file format */
    unsigned int  maxmedia;        /**< number of media in the simulation */
    unsigned int  detnum;          /**< number of detectors in the simulation */
    unsigned int  colcount;        /**< how many output files per detected photon */
    unsigned int  totalphoton;     /**< how many total photon simulated */
    unsigned int  detected;        /**< how many photons are detected (not necessarily all saved) */
    unsigned int  savedphoton;     /**< how many detected photons are saved in this file */
    float unitinmm;                /**< what is the voxel size of the simulation */
    unsigned int  seedbyte;        /**< how many bytes per RNG seed */
    float normalizer;              /**< what is the normalization factor */
    int respin;                    /**< if positive, repeat count so total photon=totalphoton*respin; if negative, total number is processed in respin subset */
    unsigned int  srcnum;          /**< number of sources for simultaneous pattern sources */
    unsigned int  savedetflag;     /**< bit-mask for storage of different types of detected photon data */
    unsigned int  totalsource;     /**< total source number when multiple sources are defined */
    int reserved[1];               /**< reserved fields for future extension */
} History;

/**
 * Data structure for photon replay
 */

typedef struct PhotonReplay {
    int*   detid;                 /**< pointer to the detector index */
    void*  seed;                  /**< pointer to the seeds of the replayed photon */
    float* weight;                /**< pointer to the detected photon weight array */
    float* tof;                   /**< pointer to the detected photon time-of-fly array */
} Replay;

/**
 * Data structure for GPU information
 */

typedef struct MCXGPUInfo {
    char name[MAX_SESSION_LENGTH];/**< name of the GPU */
    int id;                       /**< global index of the GPU, starting from 0 */
    int devcount;                 /**< total GPU count */
    int major;                    /**< major version of the CUDA device */
    int minor;                    /**< minor version of the CUDA device */
    size_t globalmem;             /**< size of the global memory in the GPU */
    size_t constmem;              /**< size of the constant memory in the GPU */
    size_t sharedmem;             /**< size of the shared memory in the GPU */
    int regcount;                 /**< size of the register file in the GPU */
    int clock;                    /**< clock in Hz of the GPU processor */
    int sm;                       /**< number of multi processors */
    int core;                     /**< number of stream processors */
    int autoblock;                /**< optimized number of blocks to launch */
    int autothread;               /**< optimized number of threads to launch */
    unsigned int maxgate;         /**< max number of time gates that can be saved in one call */
    int maxmpthread;              /**< maximum thread number per multi-processor */
} GPUInfo;

/**
 * Data structure for MCX simulation settings
 */

typedef struct MCXConfig {
    size_t nphoton;               /**<total simulated photon number*/
    unsigned int nblocksize;      /**<thread block size*/
    unsigned int nthread;         /**<num of total threads, multiple of 128*/
    int seed;                     /**<random number generator seed*/

    float4 srcpos;                /**<src position in mm*/
    float4 srcdir;                /**<src normal direction*/
    float4 srciquv;               /**<initial stokes parameter*/
    float tstart;                 /**<start time in second*/
    float tstep;                  /**<time step in second*/
    float tend;                   /**<end time in second*/
    float3 steps;                 /**<voxel sizes along x/y/z in mm*/

    uint3 dim;                    /**<domain size*/
    uint3 crop0;                  /**<sub-volume for cache*/
    uint3 crop1;                  /**<the other end of the caching box*/
    unsigned int medianum;        /**<total types of media*/
    unsigned int polmedianum;     /**<total types of media for polarized photon simulation*/
    unsigned int detnum;          /**<total detector numbers*/
    unsigned int maxdetphoton;    /**<anticipated maximum detected photons*/
    float detradius;              /**<default detector radius*/
    float sradius;                /**<source region radius, if set to non-zero, accumulation will not perform for dist<sradius*/

    Medium* prop;                 /**<optical property mapping table*/
    POLMedium* polprop;           /**<absorption and scatterer mapping table for polarized photon simulation*/
    float4* detpos;               /**<detector positions and radius, overwrite detradius*/
    float4* detdir;               /**<detector normal direction and focal length (for adjoint output type)*/
    unsigned int* sdmap;          /**<adjoint Jacobian channels: 0-based (source, detector) index pairs, 2*sdmaplen values; NULL for all Ns x Nd pairs*/
    unsigned int sdmaplen;        /**<number of channels (rows) in sdmap*/
    float4* smatrix;              /**<scattering Mueller matrix */

    unsigned int maxgate;         /**<simultaneous recording gates*/
    int respin;                   /**<number of repeatitions (if positive), or number of divisions (if negative)*/
    int printnum;                 /**<number of printed threads (for debugging)*/
    int gpuid;                    /**<the ID of the GPU to use, starting from 1, 0 for auto*/

    unsigned int* vol;            /**<pointer to the volume*/
    char session[MAX_SESSION_LENGTH]; /**<session id, a string*/
    char isrowmajor;             /**<1 for C-styled array in vol, 0 for matlab-styled array*/
    char isreflect;              /**<1 for reflecting photons at boundary,0 for exiting*/
    char isref3;                 /**<1 considering maximum 3 ref. interfaces; 0 max 2 ref*/
    char isrefint;               /**<1 to consider reflections at internal boundaries; 0 do not*/
    char isnormalized;           /**<1 to normalize the fluence, 0 for raw fluence, 2 to skip the detected-weight normalization in replay*/
    char issavedet;              /**<1 to count all photons hits the detectors*/
    char issave2pt;              /**<1 to save the 2-point distribution, 0 do not save*/
    char isgpuinfo;              /**<1 to print gpu info when attach, 0 do not print*/
    char isspecular;             /**<1 calculate the initial specular ref if outside the mesh, 0 do not calculate*/
    char issrcfrom0;             /**<1 do not subtract 1 from src/det positions, 0 subtract 1*/
    char isdumpmask;             /**<1 dump detector mask; 0 not*/
    char autopilot;              /**<0 use nthread/nblocksize; 1 auto thread/block sizes, dynamic photon dispatch; 2 auto sizes, static split*/
    char issaveseed;             /**<1 save the seed for a detected photon, 0 do not save*/
    char issaveexit;             /**<1 save the exit position and dir of a detected photon, 0 do not save*/
    char issaveref;              /**<1 save diffuse reflectance at the boundary voxels, 0 do not save*/
    char ismomentum;             /**<1 to save momentum transfer for detected photons, implies issavedet=1*/
    char istrajstokes;           /**<1 to save Stokes vector for trajectory data only */
    char isdumpjson;             /**<1 to save json */
    char internalsrc;            /**<1 all photons launch positions are inside non-zero voxels, 0 let mcx search entry point*/
    int  zipid;                  /**<data zip method "zlib","gzip","base64","lzip","lzma","lz4","lz4hc"*/
    int  ziplevel;               /**<--jdata level: compression level, 0 for the method's default*/
    int  zipthread;              /**<--jdata thread: compression threads, 0 for all cores (at most 8)*/
    int  zipshuffle;             /**<--jdata shuffle: byte-shuffle before compressing, 0 no, -1 by element size, N bytes*/
    unsigned int zipmin;         /**<--jdata min: compress arrays of more elements than this (0: all)*/
    int  bjalign;                /**<--jdata align: BJData uncompressed arrays start at multiples of this many bytes*/
    unsigned int zipchunks[8];   /**<--jdata chunk: the tile shape of a saved volume*/
    char zipchunkndim;           /**<number of zipchunks, 0: a single chunk, -1: chosen automatically*/
    char zipindex;               /**<--jdata index: 1 to save the byte offsets of the chunks (BJData)*/
    char zipconst;               /**<--jdata const: 1 to store chunks of one value as that number*/
    char srctype;                /**<0:pencil,1:isotropic,2:cone,3:gaussian,4:planar,5:pattern,\
                                         6:fourier,7:arcsine,8:disk,9:fourierx,10:fourierx2d,11:zgaussian,\
                                         12:line,13:slit,14:pencilarray,15:pattern3d,16:hyperboloid,17:ring*/
    char outputtype;             /**<'X' output is flux, 'F' output is fluence, 'E' energy deposit*/
    char outputformat;           /**<'mc2' output is text, 'nii': binary, 'img': regular json, 'ubj': universal binary json*/
    char faststep;               /**<1 use tMCimg-like approximated photon stepping (obsolete) */
    float minenergy;             /**<minimum energy to propagate photon*/
    float unitinmm;              /**<defines the length unit in mm for grid*/
    float omega;                 /**<modulation angular frequency (2*pi*f), in rad/s, for FD/RF replay*/
    float lambda;                /**<light wavelength (in nm), for polarized light simulation*/
    FILE* flog;                  /**<stream handle to print log information*/
    History his;                 /**<header info of the history file*/
    float* exportfield;          /**<memory buffer when returning the flux to external programs such as matlab*/
    float* exportjacob;          /**<memory buffer for adjoint Jacobian output (separate from forward fluence in exportfield)*/
    float* exportdetected;       /**<memory buffer when returning the partial length info to external programs such as matlab*/
    unsigned long int detectedcount;  /**<total number of detected photons*/
    char rootpath[MAX_PATH_LENGTH]; /**<sets the input and output root folder*/
    char* shapedata;             /**<a pointer points to a string defining the JSON-formatted shape data*/
    char* extrajson;             /**<a pointer points to a string defining the extra JSON input data*/
    int maxvoidstep;             /**< max number of steps that a photon can advance before reaching a non-zero voxel*/
    int voidtime;                /**<1 start counting photon time when moves inside 0 voxels; 0: count time only after enters non-zero voxel*/
    float4 srcparam1;            /**<a quadruplet {x,y,z,w} for additional source parameters*/
    float4 srcparam2;            /**<a quadruplet {x,y,z,w} for additional source parameters*/
    unsigned int srcnum;         /**<total number of pattern sources */
    float* srcpattern;           /**<a string for the source form, options include "pencil","isotropic", etc*/
    Replay replay;               /**<a structure to prepare for photon replay*/
    void* seeddata;              /**<poiinter to a buffer where detected photon seeds are stored*/
    int replaydet;               /**<the detector id for which to replay the detected photons, start from 1*/
    char seedfile[MAX_PATH_LENGTH];/**<if the seed is specified as a file (mch), mcx will replay the photons*/
    char jsonfile[MAX_PATH_LENGTH];/**<if the seed is specified as a file (mch), mcx will replay the photons*/
    unsigned int debuglevel;     /**<a flag to control the printing of the debug information*/
    unsigned int savedetflag;    /**<a flag to control the output fields of detected photon data*/
    char deviceid[MAX_DEVICE];   /**<a 0-1 mask for all the GPUs, a mask of 1 means this GPU will be used*/
    float workload[MAX_DEVICE];  /**<an array storing the relative weight when distributing photons between multiple GPUs*/
    int parentid;                /**<flag for testing if mcx is executed inside matlab*/
    unsigned int runtime;        /**<variable to store the total kernel simulation time in ms*/
    char langid[MAX_LANG_ID];    /**<lanage id, a string*/

    double energytot;            /**<total launched photon packet weights*/
    double energyabs;            /**<total absorbed photon packet weights*/
    double energyesc;            /**<total escaped photon packet weights*/
    float normalizer;            /**<normalization factor*/
    unsigned int maxjumpdebug;   /**<num of  photon scattering events to save when saving photon trajectory is enabled*/
    unsigned int debugdatalen;   /**<max number of photon trajectory position length*/
    unsigned int gscatter;       /**<after how many scattering events that we can use mus' instead of mus */
    float* exportdebugdata;      /**<pointer to the buffer where the photon trajectory data are stored*/
    uint mediabyte;              /**< how many bytes per media index, mcx supports 1, 2 and 4, 4 is the default*/
    float* dx;                   /**< anisotropic voxel spacing for x-axis */
    float* dy;                   /**< anisotropic voxel spacing for y-axis */
    float* dz;                   /**< anisotropic voxel spacing for z-axis */
    char bc[13];                 /**<boundary condition flag for [-x,-y,-z,+x,+y,+z, det(-x,-y,-z,+x,+y,+z)], last element is always NULL for string termination */
    unsigned int nphase;         /**< number of samples for inverse-cdf, will be added by 2 to include -1 and 1 on the two ends */
    float* invcdf;               /**< equal-space sampled inversion of CDF(cos(theta)) for the phase function of the zenith angle */
    unsigned int nangle;         /**< number of samples for inverse-cdf of launch angle, will be added by 2 to include -1 and 1 on the two ends */
    float* angleinvcdf;          /**< equal-space sampled inversion of CDF(cos(theta)) for the phase function of the zenith angle of photon launch */
    int srcid;                   /**< flag to control the simulation of multiple sources */
    unsigned int extrasrclen;    /**< length of additional sources */
    ExtraSrc* srcdata;           /**< buffer to store multiple source input data */
} Config;

#ifdef  __cplusplus
extern "C" {
#endif
void mcx_savedata(float* dat, size_t len, Config* cfg);
void mcx_savenii(float* dat, size_t len, char* name, int type32bit, int outputformatid, Config* cfg);
void mcx_error(const int id, const char* msg, const char* file, const int linenum);
void mcx_loadconfig(FILE* in, Config* cfg);
void mcx_saveconfig(FILE* in, Config* cfg);
void mcx_readconfig(char* fname, Config* cfg);
void mcx_writeconfig(char* fname, Config* cfg);
void mcx_initcfg(Config* cfg);
void mcx_clearcfg(Config* cfg);
void mcx_preprocess(Config* cfg);
void mcx_parsecmd(int argc, char* argv[], Config* cfg);
void mcx_usage(Config* cfg, char* exename);
void mcx_printheader(Config* cfg);
void mcx_loadvolume(char* filename, Config* cfg, int isbuf);
void mcx_normalize(float field[], float scale, size_t fieldlen, int pidx, int srcnum);
void mcx_kahanSum(float* sum, float* kahanc, float input);
int  mcx_readarg(int argc, char* argv[], int id, void* output, const char* type);
void mcx_printlog(Config* cfg, char* str);
int  mcx_remap(char* opt);
void mcx_maskdet(Config* cfg);
void mcx_dumpmask(Config* cfg);
void mcx_version(Config* cfg);
void mcx_convertrow2col(unsigned int* vol, uint3* dim);
void mcx_convertrow2col64(size_t* vol, uint3* dim);
void mcx_convertcol2row(unsigned int** vol, uint3* dim);
void mcx_convertcol2row4d(unsigned int** vol, uint4* dim);
int  mcx_loadjson(void* root, Config* cfg);
int  mcx_parsejson(char* json, Config* cfg);
void* mcx_jsonparse(const char* text);
void mcx_jsonfree(void* root);
int  mcx_parsejdataopt(const char* opt, Config* cfg);
int  mcx_hascodec(const char* name);
int  mcx_printnetlist(const char* jbuf);
int  mcx_setlang(const char* json);
const char* mcx_langname(const char* json);
int  mcx_loadjdatavolume(char* filename, Config* cfg);
void mcx_savelabelvol(uint* vol, uint* dims, float* voxelsize, char* name, int isbjd, Config* cfg);
char* mcx_jdata_encode(void* vol, int ndim, uint* dims, const char* type, int zipid, int iscol, int isbjd, size_t* len, Config* cfg);
int  mcx_jdata_decode(const char* data, size_t len, void** vol, int* ndim, uint* dims, int maxdim, char* type, Config* cfg);
int  mcx_keylookup(char* key, const char* table[]);
int  mcx_keystartwith(char* key, const char* table[]);
int  mcx_lookupindex(char* key, const char* index);
int  mcx_parsedebugopt(char* debugopt, const char* debugflag);
void mcx_savedetphoton(float* ppath, void* seeds, int count, int seedbyte, Config* cfg);
void mcx_loadseedfile(Config* cfg);
void mcx_cleargpuinfo(GPUInfo** gpuinfo);
int  mcx_isbinstr(const char* str);
int  mcx_isdevicename(const char* str);
int  mcx_isdeviceindex(const char* str);
int  mcx_devicenamematch(const char* pattern, const char* devname, int* nmatched);
void mcx_devicenamecheck(const char* pattern, int nmatched);
void mcx_progressbar(float percent, Config* cfg);
void mcx_flush(Config* cfg);
int  mcx_run_from_json(char* jsonstr);
float mcx_updatemua(unsigned int mediaid, Config* cfg);
void mcx_savejdata(char* filename, Config* cfg);
void mcx_savejnii(float* vol, int ndim, uint* dims, float* voxelsize, char* name, int isfloat, int iscol, Config* cfg);
void mcx_savebnii(float* vol, int ndim, uint* dims, float* voxelsize, char* name, int isfloat, int iscol, Config* cfg);
void mcx_savejdet(float* ppath, void* seeds, uint count, int doappend, Config* cfg);
void mcx_savejdb(float* ppath, void* seeds, uint count, int doappend, Config* cfg);
int  mcx_svmc_bgvoxel(int vol);
void mcx_loadseedjdat(char* filename, Config* cfg);
void mcx_prep_polarized(Config* cfg);
void mcx_replayinit(Config* cfg, float* detps, int dimdetps[2], int seedbyte);
void mcx_validatecfg(Config* cfg, float* detps, int dimdetps[2], int seedbyte);
unsigned int mcx_jacchannels(Config* cfg);
unsigned int* mcx_getsdmap(Config* cfg);
unsigned int* mcx_getsrcslots(Config* cfg, unsigned int* nslot);
unsigned int mcx_fieldslots(Config* cfg);
int  mcx_float2half2(float input[2]);
float mcx_half2float(unsigned short h);

extern void* mcx_lang;        /**< the translations of the specified language (a jdai value), NULL for English */
extern size_t mcx_jdata_bytes; /**< bytes of the array the last JData decoding produced, (size_t)-1 if none */
char* T_(const char* str);    /**< string translation function */

#ifdef MCX_CONTAINER
#ifdef __cplusplus
extern "C"
#endif
int  mcx_throw_exception(const int id, const char* msg, const char* filename, const int linenum);
void mcx_matlab_flush(void);
void mcx_python_flush(void);
int  mcx_python_printf(const char* format, ...);
#endif

#if defined(MCX_CONTAINER) && (defined(MATLAB_MEX_FILE) || defined(OCTAVE_API_VERSION_NUMBER))
#ifdef _OPENMP
#define MCX_FPRINTF(fp,...) {if(omp_get_thread_num()==0) {(fp==stderr) ? mexPrintf(__VA_ARGS__) : fprintf(fp,__VA_ARGS__);}}  /**< macro to print messages, calls mexPrint if inside MATLAB */
#else
#define MCX_FPRINTF(fp,...) {(fp==stderr) ? mexPrintf(__VA_ARGS__) : fprintf(fp,__VA_ARGS__);} /**< macro to print messages, calls mexPrint in MATLAB */
#endif
#elif defined(MCX_CONTAINER) && defined(PYBIND11_VERSION_MAJOR)
/* in the Python modules, the log of cfg.flog=2 (stderr, the default) goes to Python's sys.stdout, the
   role mexPrintf plays in MATLAB, so that it shows in Jupyter; only the thread that holds the GIL prints */
#ifdef _OPENMP
#define MCX_FPRINTF(fp,...) {if(omp_get_thread_num()==0) {(fp==stderr) ? mcx_python_printf(__VA_ARGS__) : fprintf(fp,__VA_ARGS__);}}
#else
#define MCX_FPRINTF(fp,...) {(fp==stderr) ? mcx_python_printf(__VA_ARGS__) : fprintf(fp,__VA_ARGS__);}
#endif
#else
#define MCX_FPRINTF(fp,...) fprintf(fp,__VA_ARGS__) /**< macro to print messages, calls fprintf in command line mode */
#endif

#if defined(MATLAB_MEX_FILE) || defined(OCTAVE_API_VERSION_NUMBER)
int mexPrintf(const char* format, ... );
#else
int mexPrintf(const char* format, ... );
#endif
int mexEvalString(const char* command);

#ifdef  __cplusplus
}
#endif

#include <stdlib.h>

#include <stdint.h>

/**
 * @brief The host random number generator that derives the per-thread seeds of the RNGs
 *
 * The xorshift128+ generator of the GPU kernels, rather than the C library rand(): rand() is
 * a different generator in glibc, macOS and MSVC, so that the same seed (-E) simulated other
 * photons on each OS, and its state is shared by all threads. The 128-bit state is filled
 * from the seed by splitmix64, so that small or consecutive seeds give unrelated states.
 */
typedef struct {
    uint64_t s[2];
} MCXHostRNG;

static inline void mcx_hostrng_seed(MCXHostRNG* rng, uint64_t seed) {
    int i;

    for (i = 0; i < 2; i++) {
        uint64_t z = (seed += ((uint64_t)0x9E3779B9U << 32 | 0x7F4A7C15U));
        z = (z ^ (z >> 30)) * ((uint64_t)0xBF58476DU << 32 | 0x1CE4E5B9U);
        z = (z ^ (z >> 27)) * ((uint64_t)0x94D049BBU << 32 | 0x133111EBU);
        rng->s[i] = z ^ (z >> 31);
    }
}

/**
 * @brief Return 32 random bits, the upper half of the next xorshift128+ output
 */
static inline unsigned int mcx_rand_uint32(MCXHostRNG* rng) {
    uint64_t s1 = rng->s[0];
    const uint64_t s0 = rng->s[1];

    rng->s[0] = s0;
    s1 ^= s1 << 23;
    rng->s[1] = s1 ^ s0 ^ (s1 >> 18) ^ (s0 >> 5);
    return (unsigned int)((rng->s[1] + s0) >> 32);
}

#endif
