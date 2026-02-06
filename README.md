# Neural Segment Tree

An implementation of the Neural Segment Tree, a Segment Tree where the monoid
composition law is learned by a deep learning model.

It answers the following problem:
    Given a sequence $a$ of length $n$ and a composition law $*$, create a datastructure
    supporting the following queries:
    
    1. Compute $a[l] * ... * a[r]$ in $O(log n)$
    2. Update $a[i] <- v$ in $O(log n)$ 

The twist is that the composition law is unknown, or rather, it is partially known
(either by a bruteforce algorithm that can compute it for small enough values, or by the knowledge of the answer to query
1. for some slices). This setup can arise in applications to biology where we know of the monoidal structure for certain 
slices and want to infer it for new ones.
In particular, note that the Neural Segment Tree can be trained only on small sequences and then used on large ones.

It can be trained in two ways:
    - feed (a,b,a*b) triplets to the monoid
    - feed answers to query 1. and backpropagate.

This repo features an implementation and tests on two toy examples (learning range sum and
maximal subarray sum queries).