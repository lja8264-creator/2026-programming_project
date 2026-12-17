"""Explicit PPO categorical commands; dynamics and success checks stay shared."""
import numpy as np


def encoding(config):return config['simulation'].get('action_encoding')


def validate(spec):
    if spec['kind']!='categorical_commands_v1':raise ValueError('Unknown categorical action encoding')
    for key in ('steering','speed'):
        bins=np.asarray(spec[key],float)
        if bins.ndim!=1 or len(bins)<3 or not np.isfinite(bins).all() or np.any(np.diff(bins)<=0):
            raise ValueError('Action bins must be finite and strictly increasing')
        if bins[0]<-1 or bins[-1]>1 or not np.any(bins==0):
            raise ValueError('Action bins require a zero command within [-1,1]')


def decode(config,action):
    spec=encoding(config)
    if spec is None:return np.asarray(action)
    a=np.asarray(action)
    if a.ndim==0 or a.shape[-1]!=2 or not np.isfinite(a).all() or np.any(a!=np.round(a)):
        raise ValueError('Categorical action must contain two integer indices')
    indices=a.astype(np.int64);result=[]
    for i,key in enumerate(('steering','speed')):
        bins=np.asarray(spec[key],np.float32)
        if np.any(indices[...,i]<0) or np.any(indices[...,i]>=len(bins)):
            raise ValueError('Categorical action index outside configured bins')
        result.append(bins[indices[...,i]])
    return np.stack(result,axis=-1)


def encode(config,command):
    spec=encoding(config)
    if spec is None:return np.asarray(command,dtype=np.float32)
    command=np.asarray(command);indices=[]
    if command.ndim==0 or command.shape[-1]!=2 or not np.isfinite(command).all():
        raise ValueError('Command must contain two finite normalized values')
    for i,key in enumerate(('steering','speed')):
        bins=np.asarray(spec[key]);indices.append(np.abs(command[...,i,None]-bins).argmin(axis=-1))
    return np.stack(indices,axis=-1).astype(np.int64)
