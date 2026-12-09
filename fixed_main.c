/*
main.c
Sam Brenn
ECE 6730 Intro to Parallel Computing
11/4/2026
Final Project - Triangle Rendering Parallelization

Takes a .ply object file and render a 256x256 image to image.ppm
The camera can be positioned by 3 different rotations (e.g. 90 45 -135)

Compile with:
    gcc -O3 main.c -o main -fopenmp -lm 

Run with:
    ./main [object file] [rot X] [rot Y] [rot Z]

*/


#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <stdint.h>
#include <omp.h>

#ifndef WIDTH
#define WIDTH 512
#endif
#ifndef HEIGHT
#define HEIGHT 512
#endif
// #define PI 3.14159
#define RUN_COUNT 1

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

    float       *distance_numerator; // precalculated numerator for distance calculation
    struct plane_data   *planeptr; // precalculated plane normal accoring to plane equation
    struct vector       *edge1; // v1 - v0
    struct vector       *edge2; // v2 - v1
    struct vector       *edge3; // v0 - v2
    struct vector       *dot1_cross; // (v2 - v0) x (v1 - v0) cross multiply
    struct vector       *dot2_cross; // (v0 - v1) x (v2 - v1) cross multiply
    struct vector       *dot3_cross; // (v1 - v2) x (v0 - v2) cross multiply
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

    // precalculated vectors initialized later
    data.planeptr   = (struct plane_data *) calloc(data.facecnt, sizeof(struct plane_data));
    data.distance_numerator = (float *) calloc(data.facecnt, sizeof(float));
    data.edge1      = (struct vector *) calloc(data.facecnt, sizeof(struct vector));
    data.edge2      = (struct vector *) calloc(data.facecnt, sizeof(struct vector));
    data.edge3      = (struct vector *) calloc(data.facecnt, sizeof(struct vector));
    data.dot1_cross = (struct vector *) calloc(data.facecnt, sizeof(struct vector));
    data.dot2_cross = (struct vector *) calloc(data.facecnt, sizeof(struct vector));
    data.dot3_cross = (struct vector *) calloc(data.facecnt, sizeof(struct vector));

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
    free(data->planeptr);
    free(data->distance_numerator);
    free(data->edge1);
    free(data->edge2);
    free(data->edge3);
    free(data->dot1_cross);
    free(data->dot2_cross);
    free(data->dot3_cross);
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


/*
Precalculates the plane normals and distance for the object, and partial
*/
void precalculate(const struct object_info *info, struct ply *obj) {
    struct face *tri; // current triangle, v0, v1, v2

    for (int i=0; i < obj->facecnt; i++) {
        tri = &(obj->faceptr[i]);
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



/*
Calculates the color of the next pixel by seeing which triangle the ray from camera to pixel intersects

Arguments: 
    pixel:  vector from which the ray from the camera is drawn. Corresponds to center of a pixel
    obj:    ply struct containing object data
    info:   filled object_info struct

Returns: 
    8 bit color of the next pixel (greyscale of each face's index)
*/
uint8_t getNextPixel(const struct vector *pixel, const struct ply *obj, const struct object_info *info) {
    // struct vector plane; // plane equation, A, B, C
    struct vector intersect; // intersection of ray and plane
    struct face *tri; // current triangle, v0, v1, v2
    struct vector ray_direction; // pixel to camera
    // float plane_dist; // plane equation distance, D
    float d, nd; // distance to triangle, components of n / d
    float dot1, dot2, dot3; // to test if intersection is within triangle
    float zbuffer = FLT_MAX; // z-buffer for the pixel
    uint8_t color = 0;

    ray_direction = vecSub(*pixel, info->camera);
    
    // for each triangle
    for (int i=0; i<obj->facecnt; i++) {
        tri = &(obj->faceptr[i]);
        // find the plane equation
        // plane = crossMultiply(vecSub(*tri->v1, *tri->v0), vecSub(*tri->v2, *tri->v0));
        // plane_dist = -dotMultiply(plane, *tri->v0);
        // find distance along image pixel ray to triangle
        // n = -dotMultiply(obj->planeptr[i].plane, info->camera) - obj->planeptr[i].plane_distance;
        d = dotMultiply(obj->planeptr[i].plane, ray_direction);
        nd = obj->distance_numerator[i] / d;

        // skip if negative (behind camera) or NaN
        if (!(nd > 0)) {
            continue; 
        }
        
        // find intersect of ray and plane
        intersect = vecAdd(info->camera, vecScalar(ray_direction, nd));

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
Calculates and writes the ppm image of the object using info

Arguments:  
    object:         ply struct containing object data
    info:           filled object_info struct
    colorbuffer:    array of image data that is returned

Returns: 
    None, but it writes to colorbuffer
*/
void calculateImagePixels(const struct ply *object, const struct object_info *info, uint8_t colorbuffer[HEIGHT][WIDTH]) {
    
    struct vector imagepix;
    struct vector t1, t2;

    // 
    for (int r=0; r<HEIGHT; r++) {
        for (int c=0; c<WIDTH; c++) {
            // next pixel ray
            t1 = vecScalar(vecSub(info->right, info->left), (float) c / (WIDTH - 1));
            t2 = vecScalar(vecSub(info->bottom, info->top), (float) r / (HEIGHT - 1));
            imagepix = vecAdd(info->topleft, vecAdd(t1, t2));
            // printf("[%i][%i] %f %f %f,\n", c, r, imagepix.x, imagepix.y, imagepix.z);
            colorbuffer[r][c] = getNextPixel(&imagepix, object, info);
        }
    }
    
}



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
        printf("Usage: ./lab5 [object file] [rot X] [rot Y] [rot Z]\n");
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

    uint8_t colorbuffer[HEIGHT][WIDTH]; // final image as an array
    double t0[RUN_COUNT], t1[RUN_COUNT], t2[RUN_COUNT], t3[RUN_COUNT], 
            t4[RUN_COUNT], t5[RUN_COUNT], t_tmp[RUN_COUNT]; // timings

    for (int r=-1; r<RUN_COUNT; r++) {
        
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
        // calculate and write to file
        calculateImagePixels(&object, &info, colorbuffer);
        
        // end timing
        if (r >= 0) {
            t5[r] = omp_get_wtime();
            t_tmp[r] = t5[r] - t0[r];
            // printf("t0:%.6f, t1:%.6f, t2:%.6f, t3:%.6f, t4:%.6f, t5:%.6f, t_tmp:%.6f\n", 
            //     t0[r], t1[r]-t0[r], t2[r]-t1[r], t3[r]-t2[r], t4[r]-t3[r], t5[r]-t4[r], t_tmp[r]);
            }
    }

    // write to output .ppm
    sprintf(buffer, "P6\n%i %i\n255\n", WIDTH, HEIGHT);
    fwrite(buffer, 1, strlen(buffer), outputfile); // header of .ppm
    for (int j=0; j<HEIGHT; j++) {
        for (int i=0; i<WIDTH; i++) {
            for (int k=0; k<3; k++) {
                fwrite(&colorbuffer[j][i], 1, 1, outputfile); // write 3 pixels so it's greyscale
            }
        }
    }

    // find median index of the overall time
    int median_index = 0; 
    qsort(t_tmp, RUN_COUNT, sizeof(double), compare);
    for (int i = 0; i < RUN_COUNT; i++) {
        if (t_tmp[RUN_COUNT/2] == t5[i] - t0[i]) {
            median_index = i;
        }
    }

    printf("Median in run %d of %d runs\n", median_index+1, RUN_COUNT);
    // printf("Thread Count: %d\n", omp_get_max_threads());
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