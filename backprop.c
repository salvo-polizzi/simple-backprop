#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* TODO list
 * Support more complex operations (linear, activations, etc)
 * Build a pool allocator for basic allocations to move away from malloc/free
 * Support tensor operations
 * Feed the input at a different time from the creation of the node
 * Build a little parser to allow user pass a string of the network architecture
 * Build a simple CLI to allow user play with different setups */

// Basic Operation Types for which we know how to compute the derivative
enum OpType {
    MUL,
    SUM,
};

// Input types of a CompNode 
//    RAW -> array of floats (raw numbers)
//    COMP -> array of functions (composite function)
enum InType {
    RAW,
    COMP
};

static char *op_names[] = {
    [MUL] = "Multiplication",
    [SUM] = "Sum",
};

/* Main struct defining the nodes of a computational graph
 *
 * On top of this structure we can build a set of basic operations
 * for which it is already known how to compute the derivative, for instance:
 * 
 * Derivative of mul: d(mul(x1,x2,...,xi))/d(xi) = xi
 * Derivative of sum: d(sum(x1,x2,...,xi))/d(xi) = 1
 * ...
 *
 * Then for each composition of function it is leveraged the chain rule. Let's say
 * we have a composition of f and g, then:
 *
 * d(f(g(x)))/d(x) = (d(f) / d(g)) * (d(g) / d(x))
 */
typedef struct CompNode {
    enum OpType ot;
    enum InType it;
    uint8_t numinputs;
    union {
        float *raw;
        struct CompNode **f;
    } input; // TODO change to inputs
    struct CompNode *consumer;
    float res;
    float *grads;
} CompNode;

/*========================= Allocation Utils ================================*/
void *safeAlloc(size_t numbytes) {
    void *ptr = malloc(numbytes);
    if (!ptr) {
        perror("Allocation Error");
        exit(1);
    }
    return ptr;
}

/*============================ CompNode struct handlers =====================*/

/* Build the CompNode structure for a specific node of the computation.
 * The structure needs some mandatory fields to be passed as parameters:
 * 
 *   OpType op -> the operation type
 *
 *   Intype in -> The input type (can be either raw numbers or composite functions)
 *   
 *   numinputs -> number of inputs coming through the node
 *
 *   finputs or rawinputs -> based on the input type one must be populated 
 *   and the other is NULL (for now the inputs must exist for the entire lifetime
 *   of the CompNode object created)
 */
CompNode *buildCompNode(enum OpType ot, enum InType it, uint8_t numinputs, 
                       CompNode **finputs, float *rawinputs) 
{
    // TODO: use a CompNode pool pointers instead of allocating every time a new ptr
    CompNode *f = safeAlloc(sizeof(*f));
    f->ot = ot;
    f->it = it;
    f->numinputs = numinputs;

    switch (f->ot) {
        case MUL:
            f->res = 1;
            break;
        case SUM:
            f->res = 0;
            break;
    }

    // TODO: use a pool allocator instead of allocating a new array for each obj
    if (it == RAW) {
        f->input.raw = safeAlloc(numinputs*sizeof(float));
        for (int i = 0; i < numinputs; i++) f->input.raw[i] = rawinputs[i];
    } else {
        f->input.f = safeAlloc(numinputs*sizeof(*finputs));
        for (int i = 0; i < numinputs; i++) {
            f->input.f[i] = finputs[i]; 
        
            /* Alloc a single consumer for each node
             * TODO Implement a list of consumers*/
            f->input.f[i]->consumer = safeAlloc(sizeof(CompNode *));
        }
    }

    // create gradient vector (initialized with 1s for chain rule)
    f->grads = safeAlloc(numinputs*sizeof(float));
    for (int i = 0; i < numinputs; i++) f->grads[i] = 1;

    f->consumer = NULL;

    return f;
} 

void printCompNode(CompNode *pf) {
    if (!pf) return;

    printf("Node %p, Operation '%s', Num Inputs: %d\n", 
            pf, op_names[pf->ot], pf->numinputs); 
    if (pf->consumer) printf("Consumer %p\n", pf->consumer);
    printf("res = %f\n", pf->res);
    for (int i = 0; i < pf->numinputs; i++) {
        printf("grads[%d] = %f\n", i, pf->grads[i]);
    }

    if (pf->it == RAW) {
        for (int i = 0; i < pf->numinputs; i++) {
            printf("input[%d] = %f\n", i, pf->input.raw[i]);
        }
    } else {
        for (int i = 0; i < pf->numinputs; i++) {
            printf("input[%d] = Operation '%s', Node %p\n", 
                    i, op_names[pf->input.f[i]->ot], pf->input.f[i]);
        }

        printf("\n");

        for (int i = 0;  i < pf->numinputs; i++) {
            printCompNode(pf->input.f[i]);
        }

    }
    printf("\n");
}

/* Forward computation: each intermediate result is stored on each node*/
void forward(CompNode *toforward) {
    if (toforward->it == RAW) {
        for (int i = 0; i < toforward->numinputs; i++) {
            switch (toforward->ot) {
                case MUL:
                    toforward->res *= toforward->input.raw[i];
                    break;
                case SUM:
                    toforward->res += toforward->input.raw[i];
                    break;
            }
        }
    } else { // Composite function: recursively call forward on children
        for (int i = 0; i < toforward->numinputs; i++) {
            forward(toforward->input.f[i]);
            switch (toforward->ot) {
                case MUL:
                    toforward->res *= toforward->input.f[i]->res;
                    break;
                case SUM:
                    toforward->res += toforward->input.f[i]->res;
                    break;
            }
        }
    }
}

void backward(CompNode *tobackward) {
    if (tobackward->consumer == NULL) {
        // calculate the gradient on last node
        for (int i = 0; i < tobackward->numinputs; i++) {
            switch (tobackward->ot) {
                // Mul derivative -> d(x1,x2,x3,...,xi,...,xn)/d(xi) = x1*x2*...*xn
                case MUL:
                    tobackward->grads[i] = 1;
                    for (int j = 0; j < tobackward->numinputs; j++) {
                        if (j == i) continue;
                        float input = (tobackward->it == RAW) ? 
                        tobackward->input.raw[j] : tobackward->input.f[j]->res;
                        tobackward->grads[i] *= input;
                    }
                    break;

                // Sum derivative -> d(x1,x2,x3,...,xi,...,xn)/d(xi) = 1
                case SUM:
                    tobackward->grads[i] = 1;
                    break;
            }
        }
    } else {
        // Node with consumer: multiply the cumulative gradient and 
        // the node gradient
        // TODO Handle logic for more consumers
        float cum_grad = 1;
        for (int i = 0; i < tobackward->consumer->numinputs; i++) {
            if (tobackward->consumer->input.f[i] == tobackward) {
                cum_grad = tobackward->consumer->grads[i]; 
                break;
            }
        }
        for (int i = 0; i < tobackward->numinputs; i++) {
            tobackward->grads[i] *= cum_grad;
            switch (tobackward->ot) {
                // Mul derivative -> d(x1,x2,x3,...,xi,...,xn)/d(xi) = x1*x2*...*xn
                case MUL:
                    for (int j = 0; j < tobackward->numinputs; j++) {
                        if (j == i) continue;
                        float input = (tobackward->it == RAW) ? 
                        tobackward->input.raw[j] : tobackward->input.f[j]->res;
                        tobackward->grads[i] *= input;
                    }
                    break;

                // Sum derivative -> d(x1,x2,x3,...,xi,...,xn)/d(xi) = 1
                case SUM:
                    tobackward->grads[i] *= 1;
                    break;
            }
        }
    }

    if (tobackward->it == COMP) {
        for (int i = 0; i < tobackward->numinputs; i++) {
            backward(tobackward->input.f[i]);
        }
    }
}

int main(void) {
    /* Simulation of a linear combination of inputs and parameters
     *
     * forward = inputs[0] * params[0] + inputs[1] * params[1] + inputs[2] * params[2]
     * 
     * backward->inputs[0] = params[0]
     * backward->inputs[1] = params[1]
     * backward->inputs[2] = params[2]
     */

    float inputs[3] = {1.5, 3.654, 0.536};
    float params[3] = {0.14, 1.53, 4.63};

    CompNode *muls[3];
    for (int i = 0; i < 3; i++) {
        float mulInputs[2] = {inputs[i], params[i]};
        muls[i] = buildCompNode(MUL, RAW, 2, NULL, mulInputs);
    }

    CompNode *sum = buildCompNode(SUM, COMP, 3, muls, NULL);

    forward(sum);
    printCompNode(sum);

    backward(sum);
    printCompNode(sum);

    /*
    float res = sum.forward();
    sum.backward();
    sum.printgrad();
    */

    return 0;
}
