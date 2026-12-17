"""Evaluate a frozen checkpoint in independent processes; preserve case order and metrics."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing
from pathlib import Path
import time
from .learning import load_policy,evaluate,evaluation_result,write_json

_MODEL=None
_NORM=None
_CONFIG=None
_OPTIONS=None


def initialize_worker(bundle,config,options):
    global _MODEL,_NORM,_CONFIG,_OPTIONS
    _CONFIG=config;_OPTIONS=options
    _MODEL,_NORM=load_policy(bundle,config)


def evaluate_case(index_case):
    index,case=index_case
    result=evaluate(_MODEL,_CONFIG,[case],_NORM,**_OPTIONS)
    return index,result['episodes']


def evaluate_bundle(bundle,config,cases,workers=1,progress_file=None,**options):
    cases=[case for case in cases if case['stage']<=options.get('stage_limit',5)]
    count=min(int(workers),len(cases))
    if workers<1:raise ValueError('Evaluation workers must be positive')
    begin=time.perf_counter();rows={}
    def progress(completed):
        if progress_file:
            path=Path(progress_file);temporary=path.with_suffix('.tmp')
            write_json(temporary,dict(bundle=str(bundle),completed=completed,total=len(cases),workers=count,
                elapsed_seconds=time.perf_counter()-begin))
            temporary.replace(path)
    progress(0)
    if count<=1:
        model,norm=load_policy(bundle,config)
        try:result=evaluate(model,config,cases,norm,**options)
        finally:
            if norm is not None:norm.close()
        progress(len(cases));return result
    with ProcessPoolExecutor(max_workers=count,mp_context=multiprocessing.get_context('spawn'),
                             initializer=initialize_worker,initargs=(str(bundle),config,options)) as pool:
        futures=[pool.submit(evaluate_case,item) for item in enumerate(cases)]
        for future in as_completed(futures):
            index,episodes=future.result();rows[index]=episodes;progress(len(rows))
    ordered=[row for index in range(len(cases)) for row in rows[index]]
    result=evaluation_result(ordered,config,options.get('deterministic',True),options.get('source','truth'))
    result.update(evaluation_workers=count,evaluation_wall_seconds=time.perf_counter()-begin)
    return result
