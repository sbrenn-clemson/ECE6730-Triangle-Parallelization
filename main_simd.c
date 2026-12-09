/*
main_simd.c
Sam Brenn
ECE 6730 Intro to Parallel Computing
Final Project - Triangle Rendering Parallelization

Takes a .ply object file and renders a WIDTH x HEIGHT image to image.ppm
The camera can be positioned by 3 different rotations (e.g. 90 45 -135)

Two render paths share this file:

  SIMD (default)
    Triangle data is stored as a struct of arrays (one 64-byte aligned float
    array per field). For each pixel, the SIMD lanes are 16 consecutive
    triangles. Every lane keeps its own running nearest hit (z and face index),
    and the 16 lanes are merged at the end. The image is split into tiles that
    OpenMP threads pick up dynamically. Every pixel makes one pass over the
    whole triangle list.

  -DUSE_SCALAR
    The original code with only bugfixes and OpenMP. It uses the same tiles as the SIMD path, 
    and every pixel makes one pass over the whole triangle list. Used as the reference image 
    and the baseline timing.

The two paths are byte-identical in output. 

Compile with:
    SIMD:    gcc -O3 -march=native -mprefer-vector-width=512 main_simd.c -o main_simd -fopenmp -lm
    Scalar:  gcc -O3 -march=native -DUSE_SCALAR main_simd.c -o main_scalar -fopenmp -lm

Optional defines: 
    -DLANES=16:         floats per SIMD register (AVX-512 = 16, AVX2 = 8, SSE = 4), SIMD only
    -DWIDTH=256:        Width of output image, replace 256
    -DHEIGHT=256:       Height of output image, replace 256
    -DRUN_COUNT=5:      How many runs to take the median of
    -DDO_WARMUP=1:      Run one warmup run before doing timing. Mostly unncessary because of precalculations
    -DTHREAD_TIMING=1:  Run timing for each individual thread. Results in lots of output

Run with:
    OMP_NUM_THREADS=64 OMP_PROC_BIND=close OMP_PLACES=cores ./main_simd [object file] [rot X] [rot Y] [rot Z]

Example: SIMD with AVX2 instructions, a 1920 x 1080 image size, rotated -90 then -45 then 45, one calculation
    gcc -O3 -march=native -mprefer-vector-width=512 main_simd.c -o main_simd -DLANES=8 -DWIDTH=1920 -DHEIGHT=1080 -DRUN_COUNT=1 -fopenmp -lm
    OMP_NUM_THREADS=64 OMP_PROC_BIND=close OMP_PLACES=cores ./main_simd Images/big_porsche.ply -90 -45 45

*/


#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <stdint.h>
#include <omp.h>

#ifndef WIDTH
#define WIDTH 1920
#endif
#ifndef HEIGHT
#define HEIGHT 1080
#endif
#ifndef RUN_COUNT
#define RUN_COUNT 5         // timed runs (the median is reported)
#endif
#ifndef DO_WARMUP
#define DO_WARMUP 0         // 1 = one untimed warm-up run first
#endif
#ifndef THREAD_TIMING
#define THREAD_TIMING 0     // 1 = print how long each thread spent rendering
#endif

// SIMD tuning 
#ifndef LANES              // floats per SIMD register (AVX-512 = 16, AVX2 = 8, SSE = 4)
#define LANES 16
#endif
#define TILE_W 64           // tile width in pixels (64 bytes of output per row)
#define TILE_H 2            // tile height in pixels

struct vector {
    float   x;
    float   y;
    float   z;
};

struct face {
    struct vector *v0;
    struct vector *v1;
    struct vector *v2;
};

struct plane_data {
    struct vector plane; // normal vector perpendicular to plane. A, B, C from plane equation
    float plane_distance; // D from plane equation
};

struct ply {
    int vertcnt;    // vertex count
    int facecnt;    // face count
    struct vector   *vertptr; // vertex vector array
    struct face     *faceptr; // face array

#ifdef USE_SCALAR
    float       *distance_numerator;    // precalculated numerator for distance calculation
    struct plane_data   *planeptr;      // precalculated plane normal accoring to plane equation
    struct vector       *edge1;         // v1 - v0
    struct vector       *edge2;         // v2 - v1
    struct vector       *edge3;         // v0 - v2
    struct vector       *dot1_cross;    // (v2 - v0) x (v1 - v0) cross multiply
    struct vector       *dot2_cross;    // (v0 - v1) x (v2 - v1) cross multiply
    struct vector       *dot3_cross;    // (v1 - v2) x (v0 - v2) cross multiply
#else
    int     padded; // facecnt rounded up to a multiple of LANES
    // struct of arrays: one 64-byte aligned array of 'padded' floats per field
    float   *nx, *ny, *nz;      // plane normal (A, B, C)
    float   *nu;                // distance numerator
    float   *v0x, *v0y, *v0z;   // vertex 0
    float   *v1x, *v1y, *v1z;   // vertex 1
    float   *v2x, *v2y, *v2z;   // vertex 2
    float   *e1x, *e1y, *e1z;   // v1 - v0
    float   *e2x, *e2y, *e2z;   // v2 - v1
    float   *e3x, *e3y, *e3z;   // v0 - v2
    float   *c1x, *c1y, *c1z;   // (v2 - v0) x (v1 - v0)
    float   *c2x, *c2y, *c2z;   // (v0 - v1) x (v2 - v1)
    float   *c3x, *c3y, *c3z;   // (v1 - v2) x (v0 - v2)
#endif
};

struct object_info {
    // bounding box
    struct vector min;      // minimum x, y, z for bounding box
    struct vector max;      // maximum x, y, z for bounding box
    struct vector center;   // center of object
    float extent;           // largest component of max - min (maximum extent of bounding box)
    // camera 
    struct vector camera;   // location of camera
    struct vector up;       // absolute up unit vector
    // camera viewport (image boundaries)
    struct vector left;     // left side of image
    struct vector right;    // right side of image
    struct vector top;      // top of image
    struct vector bottom;   // bottom of image
    struct vector topleft;  // top left corner of image
};


/*
Create vector using 3 floats
*/
struct vector makeVector(const float x, const float y, const float z) {
    struct vector data;
    data.x = x;
    data.y = y;
    data.z = z;
    return data;
}

/*
Copies vector
*/
struct vector copyVector(const struct vector source) {
    struct vector destination;
    destination.x = source.x;
    destination.y = source.y;
    destination.z = source.z;
    return destination;
}

/*
Vector addition
*/
struct vector vecAdd(const struct vector one, const struct vector two) {
    struct vector result;
    result.x = one.x + two.x;
    result.y = one.y + two.y;
    result.z = one.z + two.z;
    return result;
}

/*
Vector subtraction (one - two)
*/
struct vector vecSub(const struct vector one, const struct vector two) {
    struct vector result;
    result.x = one.x - two.x;
    result.y = one.y - two.y;
    result.z = one.z - two.z;
    return result;
}

/*
Multiply a vector by a scalar
*/
struct vector vecScalar(const struct vector vec, const float scalar) {
    struct vector result;
    result.x = scalar * vec.x;
    result.y = scalar * vec.y;
    result.z = scalar * vec.z;
    return result;
}

/*
Vector dot multiplication
*/
float dotMultiply(const struct vector one, const struct vector two) {
    return (one.x * two.x) + (one.y * two.y) + (one.z * two.z);
}

/*
Vector cross multiplication
*/
struct vector crossMultiply(const struct vector one, const struct vector two) {
    struct vector result;
    result.x = one.y * two.z - one.z * two.y;
    result.y = one.z * two.x - one.x * two.z;
    result.z = one.x * two.y - one.y * two.x;
    return result;
}

/*
Magnitude of vector
*/
float vecMagnitude(const struct vector vec) {
    return sqrt(vec.x*vec.x + vec.y*vec.y + vec.z*vec.z);
}

/*
Compare function for qsort
*/
int compare(const void *a, const void *b) {
    double arg1 = *(const double *)a;
    double arg2 = *(const double *)b;
    if (arg1 < arg2) return -1;
    if (arg1 > arg2) return 1;
    return 0;
}


/*
Parse header of a .ply file. Also leave file pointer at start of the data

Arguments:
    objectfile:     .ply file to parse header of

Returns:
    vertexcount:    number of vertices
    facecount:      number of faces    
*/
void parseHeader(FILE *objectfile, int *vertexcount, int *facecount) {
    char buffer[256] = {0};
    rewind(objectfile);
    // scan until get to end_header
    while (strncmp(buffer, "end_header", 10) != 0) {
        if (fgets(buffer, 256, objectfile) == NULL) {
            printf("Something is messed up with your file header\n");
            exit(2);
        }
        if (strncmp(buffer, "element", 7) == 0) { // if element
            if (strncmp(buffer+8, "vertex", 6) == 0) {
                *vertexcount = atoi(buffer + 14);
                if (*vertexcount <= 0) {
                    printf("Something is messed up with your file header\n");
                    exit(2);
                }
            } else if (strncmp(buffer+8, "face", 4) == 0) {
                *facecount = atoi(buffer + 12);
                if (*facecount <= 0) {
                    printf("Something is messed up with your file header\n");
                    exit(2);
                }
            }
        }
    }
}



#ifndef USE_SCALAR
/*
Allocates one 64-byte aligned array of 'padded' floats for one triangle field.
The real entries are written inparallel by precalculate().
The padded entries are 0, so the zbuffer reads numerator / demoninator as 0/0, 
which gives NaN which is rejected by nd > 0
*/
static float *allocField(const int count, const int padded) {
    // aligned_alloc wants a size that is a multiple of the alignment
    size_t bytes = ((size_t) padded * sizeof(float) + 63) / 64 * 64;
    float *field = (float *) aligned_alloc(64, bytes);
    if (field == NULL) {
        printf("Could not allocate triangle arrays\n");
        exit(1);
    }
    for (int i = count; i < padded; i++) // fill padded with zeros
        field[i] = 0.0f;
    return field;
}
#endif


/*
Parse ply file and get all vectors and faces

Returns allocated memory. Free with freeply()

Arguments:
    objectfile:     .ply file to get data from

Returns:
    ply struct containing vertex count, array of vertices, face count, array of faces
*/
struct ply getVertexFace(FILE *objectfile) {
    struct ply data;
    char buffer[256];
    int nothing, f1, f2, f3;
    float x, y, z;

    parseHeader(objectfile, &data.vertcnt, &data.facecnt);
    // printf("vert: %d, face: %d\n", data.vertcnt, data.facecnt);

    data.vertptr = (struct vector *) malloc(data.vertcnt * sizeof(struct vector));
    data.faceptr = (struct face *) malloc(data.facecnt * sizeof(struct face));

#ifdef USE_SCALAR
    // precalculated vectors initialized later
    data.planeptr   = (struct plane_data *) calloc(data.facecnt, sizeof(struct plane_data));
    data.distance_numerator = (float *) calloc(data.facecnt, sizeof(float));
    data.edge1      = (struct vector *) calloc(data.facecnt, sizeof(struct vector));
    data.edge2      = (struct vector *) calloc(data.facecnt, sizeof(struct vector));
    data.edge3      = (struct vector *) calloc(data.facecnt, sizeof(struct vector));
    data.dot1_cross = (struct vector *) calloc(data.facecnt, sizeof(struct vector));
    data.dot2_cross = (struct vector *) calloc(data.facecnt, sizeof(struct vector));
    data.dot3_cross = (struct vector *) calloc(data.facecnt, sizeof(struct vector));
#else
    // sadness
    data.padded = (data.facecnt + LANES - 1) / LANES * LANES;
    data.nx = allocField(data.facecnt, data.padded);
    data.ny = allocField(data.facecnt, data.padded);
    data.nz = allocField(data.facecnt, data.padded);
    data.nu = allocField(data.facecnt, data.padded);
    data.v0x = allocField(data.facecnt, data.padded);
    data.v0y = allocField(data.facecnt, data.padded);
    data.v0z = allocField(data.facecnt, data.padded);
    data.v1x = allocField(data.facecnt, data.padded);
    data.v1y = allocField(data.facecnt, data.padded);
    data.v1z = allocField(data.facecnt, data.padded);
    data.v2x = allocField(data.facecnt, data.padded);
    data.v2y = allocField(data.facecnt, data.padded);
    data.v2z = allocField(data.facecnt, data.padded);
    data.e1x = allocField(data.facecnt, data.padded);
    data.e1y = allocField(data.facecnt, data.padded);
    data.e1z = allocField(data.facecnt, data.padded);
    data.e2x = allocField(data.facecnt, data.padded);
    data.e2y = allocField(data.facecnt, data.padded);
    data.e2z = allocField(data.facecnt, data.padded);
    data.e3x = allocField(data.facecnt, data.padded);
    data.e3y = allocField(data.facecnt, data.padded);
    data.e3z = allocField(data.facecnt, data.padded);
    data.c1x = allocField(data.facecnt, data.padded);
    data.c1y = allocField(data.facecnt, data.padded);
    data.c1z = allocField(data.facecnt, data.padded);
    data.c2x = allocField(data.facecnt, data.padded);
    data.c2y = allocField(data.facecnt, data.padded);
    data.c2z = allocField(data.facecnt, data.padded);
    data.c3x = allocField(data.facecnt, data.padded);
    data.c3y = allocField(data.facecnt, data.padded);
    data.c3z = allocField(data.facecnt, data.padded);
#endif

    // read vertices
    for (int i=0; i<data.vertcnt; i++) {
        if (fgets(buffer, 256, objectfile) == NULL) {
            printf("Something is messed up with your file length\n");
            exit(2);
        }
        sscanf(buffer, "%f %f %f ", &x, &y, &z);
        data.vertptr[i] = makeVector(x, y, z);
    }

    // read faces
    for (int i=0; i<data.facecnt; i++) {
        if (fgets(buffer, 256, objectfile) == NULL) {
            printf("Something is messed up with your file length\n");
            exit(2);
        }
        sscanf(buffer, "%i %i %i %i ", &nothing, &f1, &f2, &f3);
        if (nothing != 3) {
            printf("Something is messed up with your file faces\n");
            exit(2);
        }
        data.faceptr[i].v0 = &(data.vertptr[f1]);
        data.faceptr[i].v1 = &(data.vertptr[f2]);
        data.faceptr[i].v2 = &(data.vertptr[f3]);
    }

    return data;
}


// free memory associated with ply struct
void freeply(struct ply *data) {
    free(data->vertptr);
    free(data->faceptr);
#ifdef USE_SCALAR
    free(data->planeptr);
    free(data->distance_numerator);
    free(data->edge1);
    free(data->edge2);
    free(data->edge3);
    free(data->dot1_cross);
    free(data->dot2_cross);
    free(data->dot3_cross);
#else
    // hope i didn't forget one i'm too lazy to run valgrind to find out
    free(data->nx);
    free(data->ny);
    free(data->nz);
    free(data->nu);
    free(data->v0x);
    free(data->v0y);
    free(data->v0z);
    free(data->v1x);
    free(data->v1y);
    free(data->v1z);
    free(data->v2x);
    free(data->v2y);
    free(data->v2z);
    free(data->e1x);
    free(data->e1y);
    free(data->e1z);
    free(data->e2x);
    free(data->e2y);
    free(data->e2z);
    free(data->e3x);
    free(data->e3y);
    free(data->e3z);
    free(data->c1x);
    free(data->c1y);
    free(data->c1z);
    free(data->c2x);
    free(data->c2y);
    free(data->c2z);
    free(data->c3x);
    free(data->c3y);
    free(data->c3z);
#endif
}




/*
Gets Bounding box of object

Arguments:
    obj:    ply struct containing object data

Returns: 
    info:   object_info struct containing bounding box's min, max, center, and extent
*/
void getBoundingBox(struct object_info *info, const struct ply obj) {
    struct vector *curVec;
    struct vector diff;

    info->min = copyVector(obj.vertptr[0]);
    info->max = copyVector(obj.vertptr[0]);
    info->extent = 0;

    for (int i=0; i<obj.vertcnt; i++) {
        curVec = &(obj.vertptr[i]);

        // find min and max of x
        if (curVec->x < info->min.x)
            info->min.x = curVec->x;
        else if (curVec->x > info->max.x)
            info->max.x = curVec->x;

        // find min and max of y
        if (curVec->y < info->min.y)
            info->min.y = curVec->y;
        else if (curVec->y > info->max.y)
            info->max.y = curVec->y;

        // find min and max of z
        if (curVec->z < info->min.z)
            info->min.z = curVec->z;
        else if (curVec->z > info->max.z)
            info->max.z = curVec->z;
    }

    // center of bounding box
    info->center = vecScalar(vecAdd(info->max, info->min), 0.5); // (max - min) / 2
    
    // largest dimension of bounding box
    diff = vecSub(info->max, info->min);
    info->extent = fmaxf(fmaxf(diff.x, diff.y), diff.z);
}



/*
rotate vec about the X axis by angle radians
*/
struct vector rotateX(struct vector vec, double angle) {
    double sine, cosine;
    struct vector res;
    sine = sin(angle);
    cosine = cos(angle);
    res.x = vec.x;
    res.y = vec.y * cosine - vec.z * sine;
    res.z = vec.y * sine + vec.z * cosine;
    return res;
}

/*
rotate vec about the Y axis by angle radians
*/
struct vector rotateY(struct vector vec, double angle) {
    double sine, cosine;
    struct vector res;
    sine = sin(angle);
    cosine = cos(angle);
    res.x = vec.x * cosine + vec.z * sine;
    res.y = vec.y;
    res.z = vec.z * cosine - vec.x * sine;
    return res;
}

/*
rotate vec about the Z axis by angle radians
*/
struct vector rotateZ(struct vector vec, double angle) {
    double sine, cosine;
    struct vector res;
    sine = sin(angle);
    cosine = cos(angle);
    res.x = vec.x * cosine - vec.y * sine;
    res.y = vec.x * sine + vec.y * cosine;
    res.z = vec.z;
    return res;
}

/*
Calculates camera position (rotations and scaling) and puts into object_info struct

Arguments:
    info:   object_info struct containing bounding box's center, and extent
    rotX:   degrees to rotate about X axis
    rotY:   degrees to rotate about Y axis
    rotZ:   degrees to rotate about Z axis

Returns: 
    info:   object_info struct with camera and up vectors assigned
*/
void getCamera(struct object_info *info, const int rotX, const int rotY, const int rotZ) {
    double theta;

    info->camera = makeVector(1, 0, 0);
    info->up = makeVector(0, 0, 1);
    
    // rotate X
    theta = M_PI / 180.0 * rotX;
    info->camera = rotateX(info->camera, theta);
    info->up = rotateX(info->up, theta);

    // rotate Y
    theta = M_PI / 180.0 * rotY;
    info->camera = rotateY(info->camera, theta);
    info->up = rotateY(info->up, theta);

    // rotate Z
    theta = M_PI / 180.0 * rotZ;
    info->camera = rotateZ(info->camera, theta);
    info->up = rotateZ(info->up, theta);

    // move and scale camera
    info->camera = vecAdd(vecScalar(info->camera, 1.5 * info->extent), info->center);
}



/*
Calculates image boundaries for an object

Arguments: 
    info:   object_info struct containing bounding box's center, extent, camera, and up

Returns: 
    info:   object_info struct with left, right, top, bottom, and topleft fields assigned
*/
void getImageBoundaries(struct object_info *info) {
    float a;
    float ratio = (float) WIDTH / HEIGHT;
    
    info->left = crossMultiply(info->up, vecSub(info->center, info->camera));
    a = vecMagnitude(info->left);
    info->left = vecAdd(vecScalar(info->left, info->extent / (2 * a) * ratio), info->center);
    info->right = crossMultiply(vecSub(info->center, info->camera), info->up);
    info->right = vecAdd(vecScalar(info->right, info->extent / (2 * a) * ratio), info->center);
    info->top = vecAdd(vecScalar(info->up, info->extent / 2), info->center);
    info->bottom = vecAdd(vecScalar(info->up, info->extent / -2), info->center);
    info->topleft = vecAdd(vecScalar(info->up, info->extent / 2), info->left);
}


#ifdef USE_SCALAR
/* =======================================================================================================================================
   Scalar reference path (array of structs)
   ======================================================================================================================================= */

/*
Precalculates the plane normals and distance for the object, and partial prdoucts for  
*/
void precalculate(const struct object_info *info, struct ply *obj) {
    #pragma omp parallel 
    {
        #pragma omp for schedule(static)
        for (int i=0; i < obj->facecnt; i++) {
            struct face *tri = &(obj->faceptr[i]); // current triangle, v0, v1, v2
            // find plane equation Ax By Cz = D
            obj->planeptr[i].plane = crossMultiply(vecSub(*tri->v1, *tri->v0), vecSub(*tri->v2, *tri->v0));
            obj->planeptr[i].plane_distance = -dotMultiply(obj->planeptr[i].plane, *tri->v0);
            // find distance numerator
            obj->distance_numerator[i] = -dotMultiply(obj->planeptr[i].plane, info->camera) - obj->planeptr[i].plane_distance;
            // edge vector precomputations
            obj->edge1[i] = vecSub(*tri->v1, *tri->v0);
            obj->edge2[i] = vecSub(*tri->v2, *tri->v1);
            obj->edge3[i] = vecSub(*tri->v0, *tri->v2);
            // common computation for finding bounds of the triangle for ray intersection from the camera
            obj->dot1_cross[i] = crossMultiply(vecSub(*tri->v2, *tri->v0), obj->edge1[i]);
            obj->dot2_cross[i] = crossMultiply(vecSub(*tri->v0, *tri->v1), obj->edge2[i]);
            obj->dot3_cross[i] = crossMultiply(vecSub(*tri->v1, *tri->v2), obj->edge3[i]);
        }
    }
}



/*
Calculates the color of the pixel by seeing which triangle the ray from the camera through it intersects

Arguments: 
    ray_direction:  direction from the camera through the pixel
    obj:            ply struct containing object data
    info:           filled object_info struct

Returns: 
    8 bit color of the pixel (greyscale of each face's index)
*/
static uint8_t getNextPixel(const struct vector *ray_direction, const struct ply *obj, const struct object_info *info) {
    struct vector intersect; // intersection of ray and plane
    struct face *tri; // current triangle, v0, v1, v2
    float d, nd; // distance to triangle, components of n / d
    float dot1, dot2, dot3; // to test if intersection is within triangle
    float zbuffer = FLT_MAX; // z-buffer for the pixel
    uint8_t color = 0;

    // for each triangle
    for (int i=0; i<obj->facecnt; i++) {
        tri = &(obj->faceptr[i]);
        // find distance along image pixel ray to triangle
        d = dotMultiply(obj->planeptr[i].plane, *ray_direction);
        nd = obj->distance_numerator[i] / d;

        // skip if negative (behind camera) or NaN
        if (!(nd > 0)) {
            continue; 
        }
        
        // find intersect of ray and plane
        intersect = vecAdd(info->camera, vecScalar(*ray_direction, nd));

        // find dot product of point and triangle
        dot1 = dotMultiply(obj->dot1_cross[i], crossMultiply(vecSub(intersect, *tri->v0), obj->edge1[i]));
        if (dot1 < 0) {
            continue;
        }
        dot2 = dotMultiply(obj->dot2_cross[i], crossMultiply(vecSub(intersect, *tri->v1), obj->edge2[i]));
        if (dot2 < 0) {
            continue;
        }
        dot3 = dotMultiply(obj->dot3_cross[i], crossMultiply(vecSub(intersect, *tri->v2), obj->edge3[i]));
        if (dot3 < 0) {
            continue;
        }
        // if at this point, the ray intersects the triangle
        if (nd < zbuffer) {
            // if closer than last triangle
            color = 155 + (i%100);
            zbuffer = nd;
        }
    }   

    return color;
}



/*
Calculates the ppm image of the object using info

Work split (same as the SIMD path):
  - the image is cut into TILE_W x TILE_H tiles, and threads take tiles dynamically
  - each pixel of a tile makes one pass over the whole triangle list

Arguments:  
    object:         ply struct containing object data
    info:           filled object_info struct
    colorbuffer:    array of image data that is returned

Returns: 
    None, but it writes to colorbuffer
*/
void calculateImagePixels(const struct ply *object, const struct object_info *info, uint8_t colorbuffer[HEIGHT][WIDTH]) {
    const int tiles_x = (WIDTH + TILE_W - 1) / TILE_W;
    const int tiles_y = (HEIGHT + TILE_H - 1) / TILE_H;
    const int ntiles = tiles_x * tiles_y;

    #pragma omp parallel 
    {
        #if THREAD_TIMING
        double t0 = omp_get_wtime();
        #endif

        #pragma omp for schedule(dynamic) nowait
        for (int tile = 0; tile < ntiles; tile++) {
            const int x0 = (tile % tiles_x) * TILE_W;
            const int y0 = (tile / tiles_x) * TILE_H;
            const int w = (x0 + TILE_W <= WIDTH)  ? TILE_W : WIDTH - x0;
            const int h = (y0 + TILE_H <= HEIGHT) ? TILE_H : HEIGHT - y0;

            for (int py = 0; py < h; py++) {
                for (int px = 0; px < w; px++) {
                    // next pixel ray
                    const struct vector t1 = vecScalar(vecSub(info->right, info->left), (float) (x0 + px) / (WIDTH - 1));
                    const struct vector t2 = vecScalar(vecSub(info->bottom, info->top), (float) (y0 + py) / (HEIGHT - 1));
                    const struct vector imagepix = vecAdd(info->topleft, vecAdd(t1, t2));
                    const struct vector ray_direction = vecSub(imagepix, info->camera);
                    colorbuffer[y0 + py][x0 + px] = getNextPixel(&ray_direction, object, info);
                }
            }
        }
        #if THREAD_TIMING
        printf("Thread %d took %.6f s\n", omp_get_thread_num(), omp_get_wtime() - t0);
        #endif
    }
}

#else // USE_SCALAR
/* =======================================================================================================================================
   SIMD path (struct of arrays)
   ======================================================================================================================================= */

/*
Precalculates the plane normals, distance numerator and edge data for every
triangle exactly the same as the scalar. Copies the result into arrays
*/
void precalculate(const struct object_info *info, struct ply *obj) {
    #pragma omp parallel for schedule(static)
    for (int i=0; i < obj->facecnt; i++) {
        // not precalculations, but reallocated for SIMD
        const struct vector v0 = *obj->faceptr[i].v0;
        const struct vector v1 = *obj->faceptr[i].v1;
        const struct vector v2 = *obj->faceptr[i].v2;

        // plane equation Ax + By + Cz = D
        const struct vector plane = crossMultiply(vecSub(v1, v0), vecSub(v2, v0));
        const float plane_distance = -dotMultiply(plane, v0);
        // distance numerator
        const float numerator = -dotMultiply(plane, info->camera) - plane_distance;
        // edge vectors
        const struct vector e1 = vecSub(v1, v0);
        const struct vector e2 = vecSub(v2, v1);
        const struct vector e3 = vecSub(v0, v2);
        // common computation for the inside-triangle tests
        const struct vector c1 = crossMultiply(vecSub(v2, v0), e1);
        const struct vector c2 = crossMultiply(vecSub(v0, v1), e2);
        const struct vector c3 = crossMultiply(vecSub(v1, v2), e3);

        // put all data into arrays for SIMD instructions
        obj->nx[i] = plane.x;
        obj->ny[i] = plane.y;
        obj->nz[i] = plane.z;
        obj->nu[i] = numerator;
        obj->v0x[i] = v0.x;
        obj->v0y[i] = v0.y;
        obj->v0z[i] = v0.z;
        obj->v1x[i] = v1.x;
        obj->v1y[i] = v1.y;
        obj->v1z[i] = v1.z;
        obj->v2x[i] = v2.x;
        obj->v2y[i] = v2.y;
        obj->v2z[i] = v2.z;
        obj->e1x[i] = e1.x;
        obj->e1y[i] = e1.y;
        obj->e1z[i] = e1.z;
        obj->e2x[i] = e2.x;
        obj->e2y[i] = e2.y;
        obj->e2z[i] = e2.z;
        obj->e3x[i] = e3.x;
        obj->e3y[i] = e3.y;
        obj->e3z[i] = e3.z;
        obj->c1x[i] = c1.x;
        obj->c1y[i] = c1.y;
        obj->c1z[i] = c1.z;
        obj->c2x[i] = c2.x;
        obj->c2y[i] = c2.y;
        obj->c2z[i] = c2.z;
        obj->c3x[i] = c3.x;
        obj->c3y[i] = c3.y;
        obj->c3z[i] = c3.z;
    }
}


/*
Inside-triangle test for one edge: dot(c, cross(intersect - p, e)).
Same operation order as dotMultiply(c, crossMultiply(vecSub(i, p), e)) in the scalar path.
// Example: dot1 = dotMultiply(obj->dot1_cross[i], crossMultiply(vecSub(intersect, *tri->v0), obj->edge1[i]));
*/
static inline __attribute__((always_inline))
float edgeTest(const float ix, const float iy, const float iz,
               const float px, const float py, const float pz,
               const float ex, const float ey, const float ez,
               const float cx, const float cy, const float cz) {
    const float ax = ix - px;
    const float ay = iy - py;
    const float az = iz - pz;
    const float rx = ay * ez - az * ey;
    const float ry = az * ex - ax * ez;
    const float rz = ax * ey - ay * ex;
    return (cx * rx + cy * ry) + cz * rz;
}

// macro to put fields of a struct into local variables of the same name
#define ALIAS(obj, name) const float  *restrict (name) = (const float *) __builtin_assume_aligned(obj->name, 64)

/*
Calculates the ppm image of the object using info

Work split:
  - the image is cut into TILE_W x TILE_H tiles, and threads take tiles dynamically
  - each pixel of a tile makes one pass over the whole triangle list
  - for each pixel, the inner loop runs over 16 triangles at a time (one per
    SIMD lane). Each lane keeps the nearest hit among the triangles it has
    seen. The lanes are merged at theend: smallest distance wins, lowest face 
    index on a tie. This gives the same answer as the sequential loop.

Arguments:  
    object:         ply struct containing object data
    info:           filled object_info struct
    colorbuffer:    array of image data that is returned

Returns: 
    None, but it writes to colorbuffer
*/
void calculateImagePixels(const struct ply *object, const struct object_info *info, uint8_t colorbuffer[HEIGHT][WIDTH]) {
    const int tiles_x = (WIDTH + TILE_W - 1) / TILE_W;
    const int tiles_y = (HEIGHT + TILE_H - 1) / TILE_H;
    const int ntiles = tiles_x * tiles_y;
    const int padded = object->padded;

    const struct vector camera = info->camera;
    const struct vector span_x = vecSub(info->right, info->left);
    const struct vector span_y = vecSub(info->bottom, info->top);
    const struct vector topleft = info->topleft;
    const float camx = camera.x, camy = camera.y, camz = camera.z;

    ALIAS(object, nx); ALIAS(object, ny); ALIAS(object, nz); 
    ALIAS(object, nu); 
    ALIAS(object, v0x); ALIAS(object, v0y); ALIAS(object, v0z); 
    ALIAS(object, v1x); ALIAS(object, v1y); ALIAS(object, v1z); 
    ALIAS(object, v2x); ALIAS(object, v2y); ALIAS(object, v2z); 
    ALIAS(object, e1x); ALIAS(object, e1y); ALIAS(object, e1z); 
    ALIAS(object, e2x); ALIAS(object, e2y); ALIAS(object, e2z);  
    ALIAS(object, e3x); ALIAS(object, e3y); ALIAS(object, e3z); 
    ALIAS(object, c1x); ALIAS(object, c1y); ALIAS(object, c1z); 
    ALIAS(object, c2x); ALIAS(object, c2y); ALIAS(object, c2z);  
    ALIAS(object, c3x); ALIAS(object, c3y); ALIAS(object, c3z); 

    #pragma omp parallel
    {
        #if THREAD_TIMING
        double t0 = omp_get_wtime();
        #endif

        #pragma omp for schedule(dynamic) nowait
        for (int tile = 0; tile < ntiles; tile++) {
            const int x0 = (tile % tiles_x) * TILE_W;
            const int y0 = (tile / tiles_x) * TILE_H;
            const int w = (x0 + TILE_W <= WIDTH)  ? TILE_W : WIDTH - x0;
            const int h = (y0 + TILE_H <= HEIGHT) ? TILE_H : HEIGHT - y0;

            for (int py = 0; py < h; py++) {
                for (int px = 0; px < w; px++) {
                    // ray direction (same arithmetic as the scalar path)
                    const struct vector t1 = vecScalar(span_x, (float) (x0 + px) / (WIDTH - 1));
                    const struct vector t2 = vecScalar(span_y, (float) (y0 + py) / (HEIGHT - 1));
                    const struct vector imagepix = vecAdd(topleft, vecAdd(t1, t2));
                    const struct vector rd = vecSub(imagepix, camera);
                    const float rx = rd.x, ry = rd.y, rz = rd.z;

                    // nearest hit seen by each lane so far
                    float zl[LANES];    // distance
                    int il[LANES];      // index
                    for (int l = 0; l < LANES; l++) {
                        zl[l] = FLT_MAX;
                        il[l] = -1;
                    }

                    // one pass over the whole triangle list, LANES triangles at a time
                    for (int b = 0; b < padded; b += LANES) {
                        #pragma omp simd
                        for (int l = 0; l < LANES; l++) {
                            const int i = b + l;

                            // distance along the pixel ray to the triangle's plane
                            const float d  = (nx[i] * rx + ny[i] * ry) + nz[i] * rz;
                            const float nd = nu[i] / d;

                            // point where the ray meets the plane
                            const float ix = camx + nd * rx;
                            const float iy = camy + nd * ry;
                            const float iz = camz + nd * rz;

                            // inside-triangle tests
                            const float dot1 = edgeTest(ix, iy, iz, v0x[i], v0y[i], v0z[i],
                                                        e1x[i], e1y[i], e1z[i], c1x[i], c1y[i], c1z[i]);
                            const float dot2 = edgeTest(ix, iy, iz, v1x[i], v1y[i], v1z[i],
                                                        e2x[i], e2y[i], e2z[i], c2x[i], c2y[i], c2z[i]);
                            const float dot3 = edgeTest(ix, iy, iz, v2x[i], v2y[i], v2z[i],
                                                        e3x[i], e3y[i], e3z[i], c3x[i], c3y[i], c3z[i]);

                            // same conditions as the three sequential 'continue's: 
                            // in front of the  camera (false for NaN), not outside any edge, and nearer
                            const int hit = (nd > 0.0f) & !(dot1 < 0.0f) & !(dot2 < 0.0f)
                                          & !(dot3 < 0.0f) & (nd < zl[l]);
                            zl[l] = hit ? nd : zl[l];
                            il[l] = hit ? i  : il[l];
                        }
                    }

                    // merge the lanes; nearest wins, lowest face index on a tie
                    float best_z = FLT_MAX;
                    int   best_i = -1;
                    for (int l = 0; l < LANES; l++) {
                        if (il[l] >= 0 &&
                            (zl[l] < best_z || (zl[l] == best_z && il[l] < best_i))) {
                            // if it has a lower distance than the current best. 
                            // The OR is to ensure exact match with the order of the continues in the sequential version
                            best_z = zl[l];
                            best_i = il[l];
                        }
                    }
                    colorbuffer[y0 + py][x0 + px] = (best_i < 0) ? 0 : (uint8_t) (155 + (best_i % 100));
                }
            }
        }

        #if THREAD_TIMING
        printf("Thread %d took %.6f s\n", omp_get_thread_num(), omp_get_wtime() - t0);
        #endif
    }
}
#endif // USE_SCALAR


/*
Input validation and calls to other functions
*/
int main (int argc, char *argv[]) {
    FILE *objectfile;
    FILE *outputfile;
    int x, y, z; // rotations
    char buffer[256];
    struct ply object;
    struct object_info info;

    if (argc != 5) {
        printf("Usage: ./main [object file] [rot X] [rot Y] [rot Z]\n");
        exit(0);
    }
    
    // open files
    objectfile = fopen(argv[1], "r");
    if (objectfile == NULL) {
        printf("File %s could not be opened or doesn't exist\n", argv[1]);
        exit(1);
    }
    outputfile = fopen("image.ppm", "wb");
    if (outputfile == NULL) {
        printf("File image.ppm could not be written to\n");
        exit(1);
    }

    // verify rotations
    x = atoi(argv[2]);
    y = atoi(argv[3]);
    z = atoi(argv[4]);
    if (x < -360 || x > 360 || (x == 0 && strcmp(argv[2], "0") != 0)) {
        printf("Rotation values X of %s is not in the range -360 to 360\n", argv[2]);
        exit(1);
    }
    if (y < -360 || y > 360 || (y == 0 && strcmp(argv[3], "0") != 0)) {
        printf("Rotation values Y of %s is not in the range -360 to 360\n", argv[3]);
        exit(1);
    }
    if (z < -360 || z > 360 || (z == 0 && strcmp(argv[4], "0") != 0)) {
        printf("Rotation values Z of %s is not in the range -360 to 360\n", argv[4]);
        exit(1);
    }


    object = getVertexFace(objectfile);
    fclose(objectfile);

    // final image as an array (static: 2 MB at 1920x1080)
    static uint8_t colorbuffer[HEIGHT][WIDTH];
    double t0[RUN_COUNT], t1[RUN_COUNT], t2[RUN_COUNT], t3[RUN_COUNT], 
            t4[RUN_COUNT], t5[RUN_COUNT], t_tmp[RUN_COUNT]; // timing

    #if DO_WARMUP
        int r = -1;
    #else
        int r = 0;
    #endif
    for (; r<RUN_COUNT; r++) {
        
        // start timing
        if (r >= 0) t0[r] = omp_get_wtime();

        // get info about object and camera
        getBoundingBox(&info, object);
        if (r >= 0) t1[r] = omp_get_wtime();
        getCamera(&info, x, y, z);
        if (r >= 0) t2[r] = omp_get_wtime();
        getImageBoundaries(&info);
        if (r >= 0) t3[r] = omp_get_wtime();

        // precalculate certain vectors for each triangle
        precalculate(&info, &object);
        if (r >= 0) t4[r] = omp_get_wtime();
        
        // calculate pixels
        calculateImagePixels(&object, &info, colorbuffer);
        
        // end timing
        if (r >= 0) {
            t5[r] = omp_get_wtime();
            t_tmp[r] = t5[r] - t0[r];
        }
    }

    // write to output .ppm (one fwrite per row)
    sprintf(buffer, "P6\n%i %i\n255\n", WIDTH, HEIGHT);
    fwrite(buffer, 1, strlen(buffer), outputfile); // header of .ppm
    uint8_t *rowbuf = (uint8_t *) malloc(WIDTH * 3);
    
    for (int j=0; j<HEIGHT; j++) {
        for (int i=0; i<WIDTH; i++) {
            rowbuf[3*i] = rowbuf[3*i + 1] = rowbuf[3*i + 2] = colorbuffer[j][i]; // 3 bytes so it's greyscale
        }
        fwrite(rowbuf, 1, WIDTH * 3, outputfile);
    }
    free(rowbuf);

    // find median index of the overall time
    int median_index = 0; 
    qsort(t_tmp, RUN_COUNT, sizeof(double), compare);
    for (int i = 0; i < RUN_COUNT; i++) {
        if (t_tmp[RUN_COUNT/2] == t5[i] - t0[i]) {
            median_index = i;
        }
    }

#ifdef USE_SCALAR
    printf("Mode: scalar\n");
#else
    printf("Mode: SIMD (%d lanes, tile %dx%d)\n", LANES, TILE_W, TILE_H);
#endif
    printf("Threads: %d, image %dx%d, %d faces\n", omp_get_max_threads(), WIDTH, HEIGHT, object.facecnt);
    printf("Median in run %d of %d runs\n", median_index+1, RUN_COUNT);
    printf("Bounding Box: %.6f s\n", t1[median_index] - t0[median_index]);
    printf("Camera: %.6f s\n", t2[median_index] - t1[median_index]);
    printf("Image Boundaries: %.6f s \n", t3[median_index] - t2[median_index]);
    printf("Precalculations: %.6f s\n", t4[median_index] - t3[median_index]);
    printf("Calculate Pixels: %.6f s \n", t5[median_index] - t4[median_index]);
    printf("Full render: %.6f s\n", t5[median_index] - t0[median_index]);
    
    fclose(outputfile);
    freeply(&object);

    return 0;
}