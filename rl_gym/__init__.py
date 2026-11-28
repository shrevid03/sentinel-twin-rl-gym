"""Sentinel RL Gym: a sequential fraud-defence environment built on the Sentinel Twin.

A defender chooses the risk policy for each simulated day; an adaptive attacker reacts to what got caught; a review
queue with limited capacity, delayed chargebacks and customer churn carry consequences forward. Every risk score in the
environment comes from the shipped engine (GAT + known-fraud-neighbour signal + rules), computed once by
rl_gym/library.py and replayed, so training is fast without approximating the engine.
"""
