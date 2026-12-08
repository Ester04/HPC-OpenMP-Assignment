#include <stdio.h>
#include <unistd.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>

/* Include polybench common header. */
extern "C"
{
#include <polybench.h>
}

/* Include benchmark-specific header. */
/* Default data type is double, default size is 1024. */
#include "lu.h"
#define BLOCK_WARP 32
#define BLOCK_Y 8
#define CEIL_DIV(a, b) (((a) + (b) - 1) / (b))

/* Array initialization. */
static void init_array(int n, DATA_TYPE POLYBENCH_2D(A, N, N, n, n))
{
    int i, j;

    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
            A[i][j] = (DATA_TYPE)((i + 2 * j) % 16) / 16; // values in [0,1)

    for (i = 0; i < n; i++)
        A[i][i] = (DATA_TYPE)n; // diagonal dominant
}

/* DCE code. Must scan the entire live-out data.
   Can be used also to check the correctness of the output. */
static void print_array(int n,
                        DATA_TYPE POLYBENCH_2D(A, N, N, n, n))

{
    int i, j;

    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
        {
            fprintf(stderr, DATA_PRINTF_MODIFIER, A[i][j]);
            if ((i * n + j) % 20 == 0)
                fprintf(stderr, "\n");
        }
    fprintf(stderr, "\n");
}

// idea -> give to the kernel the transpose matrix to compute multipliers in
// a single row, maximizing bandwith (no stride access)
__global__ void kernel_multipliers(DATA_TYPE POLYBENCH_2D(A, N, N, n, n), int pivot, int n)
{
    int id = threadIdx.x + blockDim.x * blockIdx.x;
    // the block covers only the section of the row that is computed
    // so, the first thread (id = 0) should be mapped directly on the pivot
    // use pivot id as offset to center the block on the correct row section
    int matrix_id = id + pivot + 1;
    if (matrix_id < n)
    {
        A[matrix_id][pivot] = A[matrix_id][pivot] / A[pivot][pivot];
    }
}

// transponing the matrix we can optimize also the access in the update, making them coalhessence
/**
 * Origianl method:
 *  Iterate by row under the pivot:
 *    iterate by column as k:
 *        update element[row][k] using element[pivot][k]
 *
 * Transpose method not optimized (equal to original):
 *  Iterate by column on the rightside of the pivot:
 *     iterate on the row as k:
 *        update element[k][column] with element[k][pivot]
 *
 *
 */
__global__ void kernel_update(DATA_TYPE POLYBENCH_2D(A, N, N, n, n), int pivot, int n)
{
    __shared__ DATA_TYPE pivot_row[BLOCK_WARP];
    __shared__ DATA_TYPE multipliers[BLOCK_Y];

    int col = threadIdx.x + blockDim.x * blockIdx.x + pivot + 1;
    int row = threadIdx.y + blockDim.y * blockIdx.y + pivot + 1;

    // the first thread of the block, load the multipliers of that analyzed row
    // even if the row is splitted in multiple blocks, the firs thread must load the multipliers for that row
    // x == 0 -> first column of the block
    if (threadIdx.x == 0 && row < n)
        multipliers[threadIdx.y] = A[row][pivot];

    // the threads of the first row of the block must load the pivot row
    if (threadIdx.y == 0 && col < n)
        pivot_row[threadIdx.x] = A[pivot][col];

    // sync the threads of the block have the updated cache
    __syncthreads();

    if (col < n && row < n)
    {
        // use y for the multiplers, because all the threads on the same row have the same y but different x.
        // also the multiplier is mapped into thredIdx.y

        // same as the pivot, all the threads on the same x has the same pivot element
        A[row][col] = A[row][col] - multipliers[threadIdx.y] * pivot_row[threadIdx.x];
    }
}

/* Main computational kernel. The whole function will be timed,
   including the call and return. */
/**
 * Shared memory is shared among all threads of the same block.
 * the resuse is useful when more threads of the same block access the same info.
 * with this implementation at each itearation (due to dependencies) all the
 * block must be re-created, so the information cannot be shared among thread of each
 * general K iteration.
 *
 * instead, multipliers and pivot row is used for each thread in the block.
 * each thread uses the multipliers to update the row, and also uses
 * the pivot row for the update, so the data is re-used among threads
 */
static void kernel_lu(int n,
                      DATA_TYPE POLYBENCH_2D(A, N, N, n, n))
{
    int i, j, k;

    for (k = 0; k < _PB_N; k++)
    {
        int dim = n - k;
        kernel_multipliers<<<CEIL_DIV(n, BLOCK_WARP), BLOCK_WARP>>>(A, k, n);

        dim3 blockSizeUpdate(BLOCK_WARP, BLOCK_Y);
        dim3 gridSizeUpdate(CEIL_DIV(dim, blockSizeUpdate.x), CEIL_DIV(dim, blockSizeUpdate.y));

        kernel_update<<<gridSizeUpdate, blockSizeUpdate>>>(A, k, n);
    }

    cudaDeviceSynchronize();
}

static int8_t verifyResult(int n, DATA_TYPE POLYBENCH_2D(A, N, N, n, n),
                           DATA_TYPE POLYBENCH_2D(Aref, N, N, n, n))
{
    double maxErr = 0.0;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
        {
            double e = fabs((double)A[i][j] - (double)Aref[i][j]);
            if (e > maxErr)
                maxErr = e;
        }
    fprintf(stderr, "Max error: %g\n", maxErr);
    return maxErr < 1e-9 ? 1 : -1;
}

static void kernel_lu_cpu(int n, DATA_TYPE POLYBENCH_2D(A, N, N, n, n))
{
    int i, j, k;

    for (k = 0; k < _PB_N; k++)
    {
        for (j = k + 1; j < _PB_N; j++)
            A[j][k] = A[j][k] / A[k][k];
        for (i = k + 1; i < _PB_N; i++)
            for (j = k + 1; j < _PB_N; j++)
                A[i][j] = A[i][j] - A[i][k] * A[k][j];
    }
}

int main(int argc, char **argv)
{
    /* Retrieve problem size. */
    int n = N;

    /* Variable declaration/allocation. */
    // use malloc to create the matrix
    // POLYBENCH_2D_ARRAY_DECL(A, DATA_TYPE, N, N, n, n);

    DATA_TYPE(*A)
    [N][N];

    // allocate using malloc managed in the UVM
    cudaMallocManaged(&A, sizeof(DATA_TYPE) * N * N);

    /* Initialize array(s). */
    init_array(n, POLYBENCH_ARRAY(A));

    /* Start timer. */
    polybench_start_instruments;

    /* Run kernel. */
    kernel_lu(n, POLYBENCH_ARRAY(A));

    /* Stop and print timer. */
    polybench_stop_instruments;
    polybench_print_instruments;

#ifdef VERIFY
    DATA_TYPE(*B)
    [N][N];

    cudaMallocManaged(&B, sizeof(DATA_TYPE) * N * N);
    init_array(n, POLYBENCH_ARRAY(B));

    kernel_lu_cpu(n, POLYBENCH_ARRAY(B));
    int8_t checkEqual = verifyResult(n, POLYBENCH_ARRAY(A), POLYBENCH_ARRAY(B));
    fprintf(stderr, "Check Result equality: %d\n", checkEqual);
    cudaFree(B);
#endif

    /* Prevent dead-code elimination. All live-out data must be printed
       by the function call in argument. */
    polybench_prevent_dce(print_array(n, POLYBENCH_ARRAY(A)));

    /* Be clean. */
    // POLYBENCH_FREE_ARRAY(A);
    cudaFree(A);

    return 0;
}
