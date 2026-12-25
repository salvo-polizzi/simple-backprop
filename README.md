# Simple Backpropagation Simulator

This is a tiny side project I'm implementing for learning purposes. The goal here is to catch the basic ideas behind the backpropagation algorithm by implementing it in pure C without any fancy library. As a side note, believe it or not, this was built without AI help not because I don't think AI is useful, but because I believe that when you want to learn to implement something, building it from scratch makes your understanding stronger.

## Main ideas

### Computational Graph

One of the most fascinating ideas, in my opinion, about backpropagation is the **Computational Graph** data structure: here the idea is to have a `CompNode` struct for each Computational Node of the graph defined this way:

```C
typedef struct CompNode {
    enum OpType ot;
    enum InType it;
    uint8_t numinputs;
    union {
        float *raw;
        struct CompNode **f;
    } input; 
    struct CompNode *consumer;
    float res;
    float *grads;
} CompNode;
```
Basically every node keeps information about the result computed in the forward pass in the `res` variable and the gradients for each input in the `grads` array. In addition, a pointer to the inputs and consumers of the node is kept to be able to pass informations to parent and children of a node in the graph.

### Forward and Backward pass

Backpropagation algorithm is made of 2 steps:
- Forward Pass: what happens is that each node computes his operation on the input values (that could be either raw values or results of previous computation). This is implemented in the `forward` function.
- Backward Pass: to calculate the gradient with respect to each input of the node, in this pass the **chain rule** is leveraged. This is the rule to calculate the gradient of a composite function (that is what a network implements):

```
d(f(g(x)))/d(x) = d(f(g(x)))/d(g(x)) * d(g(x))/d(x)
```

## Compile and Run

Build the program using `make`:

```sh
make
```

Run the compiled binary:

```sh
./backprop
```

Or build and run in a single step:

```sh
make run
```

To remove the compiled binary:

```sh
make clean
```

## TODO list
The project is still in its initial phases and there are lots of things that I'd like to implement. A basic list is the following:
* Support more complex operations (linear, activations, etc)
* Build a pool allocator for basic allocations to move away from malloc/free
* Build a `CompGraph` data structure to have a simpler API for handling nodes
* Support tensor operations
* Feed the input at a different time from the creation of the node
* Build a little parser to allow user pass a string of the network architecture
* Build a simple CLI to allow user play with different setups
