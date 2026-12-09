/*
lab5.c
Sam Brenn
ECE 6680 Embedded Computing
3/19/2025
Lab5 - Triangle Rendering

Takes a .ply object file and render a 256x256 image to image.ppm
The camera can be positioned by 3 different rotations (e.g. 90 45 -135)

Compile with:
    gcc -O3 lab5.c -o lab5 -lm

Run with:
    ./lab5 [object file] [rot X] [rot Y] [rot Z]

*/


#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <stdint.h>

#define WIDTH 1024
#define HEIGHT 1024
#define PI 3.14159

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

struct ply {
    int vertcnt;    // vertex count
    int facecnt;    // face count
    struct vector   *vertptr; // vertex vector array
    struct face     *faceptr; // face array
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
    theta = PI / 180 * rotX;
    info->camera = rotateX(info->camera, theta);
    info->up = rotateX(info->up, theta);

    // rotate Y
    theta = PI / 180 * rotY;
    info->camera = rotateY(info->camera, theta);
    info->up = rotateY(info->up, theta);

    // rotate Z
    theta = PI / 180 * rotZ;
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
    
    info->left = crossMultiply(info->up, vecSub(info->center, info->camera));
    a = vecMagnitude(info->left);
    info->left = vecAdd(vecScalar(info->left, info->extent / (2 * a)), info->center);
    info->right = crossMultiply(vecSub(info->center, info->camera), info->up);
    info->right = vecAdd(vecScalar(info->right, info->extent / (2 * a)), info->center);
    info->top = vecAdd(vecScalar(info->up, info->extent / 2), info->center);
    info->bottom = vecAdd(vecScalar(info->up, info->extent / -2), info->center);
    info->topleft = vecAdd(vecScalar(info->up, info->extent / 2), info->left);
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
uint8_t getNextPixel(const struct vector pixel, const struct ply obj, const struct object_info info) {
    struct vector plane; // plane equation, A, B, C
    struct vector intersect; // intersection of ray and plane
    struct face *tri; // current triangle, v0, v1, v2
    float plane_dist; // plane equation distance, D
    float n, d; // distance to triangle, components of n / d
    float dot1, dot2, dot3; // to test if intersection is within triangle
    float zbuffer = FLT_MAX; // z-buffer for the pixel
    uint8_t color = 0;
    
    // for each triangle
    for (int i=0; i<obj.facecnt; i++) {
        tri = &(obj.faceptr[i]);
        // find the plane equation
        plane = crossMultiply(vecSub(*tri->v1, *tri->v0), vecSub(*tri->v2, *tri->v0));
        plane_dist = -dotMultiply(plane, *tri->v0);
        // find distance along image pixel ray to triangle
        n = -dotMultiply(plane, info.camera) - plane_dist;
        d = dotMultiply(plane, vecSub(pixel, info.camera));
        // find intersect of ray and plane
        intersect = vecAdd(info.camera, vecScalar(vecSub(pixel, info.camera), n/d));

        // find dot product of point and triangle
        dot1 = dotMultiply(crossMultiply(vecSub(*tri->v2, *tri->v0), vecSub(*tri->v1, *tri->v0)), crossMultiply(vecSub(intersect, *tri->v0), vecSub(*tri->v1, *tri->v0)));
        if (dot1 < 0) {
            continue;
        }
        dot2 = dotMultiply(crossMultiply(vecSub(*tri->v0, *tri->v1), vecSub(*tri->v2, *tri->v1)), crossMultiply(vecSub(intersect, *tri->v1), vecSub(*tri->v2, *tri->v1)));
        if (dot2 < 0) {
            continue;
        }
        dot3 = dotMultiply(crossMultiply(vecSub(*tri->v1, *tri->v2), vecSub(*tri->v0, *tri->v2)), crossMultiply(vecSub(intersect, *tri->v2), vecSub(*tri->v0, *tri->v2)));
        if (dot3 < 0) {
            continue;
        }
        // if at this point, the ray intersects the triangle
        if (n/d < zbuffer) {
            // if closer than last triangle
            color = 155 + (i%100);
	    zbuffer = n/d;
        }
    }   
    
    return color;
}



/*
Calculates and writes the ppm image of the object using info

Arguments:  
    object:     ply struct containing object data
    info:       filled object_info struct
    output:     file to write image data to

Returns: 
    None, but it writes to output
*/
void calculateImagePixelsAndWrite(const struct ply object, const struct object_info info, FILE *output) {
    uint8_t colorbuffer[WIDTH][HEIGHT];
    struct vector imagepix;
    struct vector t1, t2;

    // 
    for (int c=0; c<WIDTH; c++) {
        for (int r=0; r<HEIGHT; r++) {
            // next pixel ray
            t1 = vecScalar(vecSub(info.right, info.left), (float) c / (WIDTH - 1));
            t2 = vecScalar(vecSub(info.bottom, info.top), (float) r / (HEIGHT - 1));
            imagepix = vecAdd(info.topleft, 
                            vecAdd(
                                t1,
                                t2
                            )
                        );
            // printf("[%i][%i] %f %f %f,\n", c, r, imagepix.x, imagepix.y, imagepix.z);
            colorbuffer[c][r] = getNextPixel(imagepix, object, info);
        }
    }
    for (int i=0; i<WIDTH; i++) {
        for (int j=0; j<HEIGHT; j++) {
            for (int k=0; k<3; k++) {
                fwrite(&colorbuffer[i][j], 1, 1, output); // write 3 pixels so it's greyscale
            }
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

    // adjust so camera default is the right place
    x = x - 90;
    z = z + 180;


    object = getVertexFace(objectfile);
    fclose(objectfile);
    /*
    printf("Vectors: \n");
    for (int i=0; i<object.vertcnt; i++) {
        printf("[%d] [%p] %f %f %f\n", i, &object.vertptr[i], object.vertptr[i].x, object.vertptr[i].y, object.vertptr[i].z);
    }
    printf("Faces: \n");
    for (int i=0; i<object.facecnt; i++) {
        printf("[%d] %p %p %p\n", i, object.faceptr[i].v1, object.faceptr[i].v2, object.faceptr[i].v3);
    }
    */

    // get info about object and camera
    getBoundingBox(&info, object);
    getCamera(&info, x, y, z);
    getImageBoundaries(&info);

    // calculate and write to file
    sprintf(buffer, "P6\n%i %i\n255\n", WIDTH, HEIGHT);
    fwrite(buffer, 1, strlen(buffer), outputfile); // header of .ppm
    calculateImagePixelsAndWrite(object, info, outputfile);
    
    fclose(outputfile);
    freeply(&object);

    return 0;
}
