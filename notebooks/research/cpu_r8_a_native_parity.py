# Databricks notebook source
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu

# COMMAND ----------

# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0 packaging==25.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

"""Vincent A engineering diagnostic. No release, external transfer, or sealed task."""
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

PINS = {
    "bridge/checkpoint_custody.py": "06c0eb1701a7368be3039f774388bb364c5f8809a7a4a1fbff1f1e09e6009cd9",
    "bridge/github_journal.py": "5b7cd7ced3728b962d0042c27316409afae2ee9e21d3580c238b08b55149d65b",
    "bridge/github_checkpoint.py": "52e801b19aee3b330da24d6857f252f8fc43c52b3f46168289061172629f740c",
    "bridge/private_v9b_bundle.py": "2f646d7fa07e7bcd6a3ce40a7e7072f4a0e32c03abba81dc53e45944e101ad20",
    "experiments/v9b_engine/__init__.py": "1a98e0f08599aeff83840005dfbae4efb531c369db3e1752451a357da81699d1",
    "experiments/v9b_engine/checkpoint.py": "c5f2c1a6ffc1dfc0fad20903525612de5aec268b224b770c645036de88a60231",
    "experiments/v9b_engine/durable_fit.py": "e33eae98806556308fe68f832e8aff309411324befc5a5ae919b3441a6d70286",
    "experiments/v9b_engine/fit.py": "386cf30536d8dd185cbb008f8a50e60a99ca6e7d1f18f25e0c10d5de7ac50151",
    "experiments/v9b_engine/optimizer.py": "b91664313ae40595b3354c23ef2be855b9ae474450e8a3acbf1ba3f447bb3e5e",
    "experiments/v9b_engine/objective.py": "8ce7021325f79d3d7b808778b9bf447caa6c53b756695aed77f81c2f6fe4d977",
    "experiments/v9b_engine/remat.py": "741224116d4a3030b5448cf2c93c563d5c900b90a9db8cefe2cf5ab5017ebd4f",
    "experiments/v9b_engine/resources.py": "30ef5f1888a13636e2c6e7e98d8bf23c6dfc4c4e14970710d0e68d07f2cfdd54",
    "experiments/v9b_engine/train.py": "5402b878c409611d3be0c0d996463da8f0e85815d9a43f79aebcffe30b4d3d7a",
    "experiments/v9b_engine/workload.py": "620640a712a096dda77faed7d68a5a8cd6ce99b30fac7d6356886501563337a4",
    "experiments/v9b_engine/workspace.py": "a352652c198bcf25e059afe0cbc08b6de5ea0962e29834b0f522d210ad943009",
    "experiments/v9b_next/requirements.lock": "29f06ec11087aed077c65725a1404d7f444048c51cd3e89909fa373df978dae0",
    "experiments/v9b_r3/cpu_acceleration.py": "fb234addb2c206056e882c7232218235c93a2649ca6ab1ab5fa8af6aab78195c",
    "experiments/v9b_r3/cpu_inference_acceleration.py": "81ec9fc6ad1d8e34a06efe6710248e60f7b86cd9e6b75e4db02c84793b3bd114",
    "experiments/v9b_r3/cpu_runtime.py": "31d1acd2fb35a4d0e53aca196ec305e67340678fb7a9b7922bd070c115cc7d68",
    "experiments/v9b_round5/__init__.py": "74347dd01cac8157b314481a38a27a90746400e87781986be4436f0e9b213090",
    "experiments/v9b_round5/curriculum.py": "40f766322af24854a501e6f69391e5d0d8b35afddcfa15329ad95381cb7d63c2",
    "experiments/v9b_round5/hardware.py": "a4bd030a37350ce185cca6ad7344803439f25060efc3ecf3c7be43a7858f929b",
    "experiments/v9b_round5/learning.py": "795764f314a28811f33d7c23a68841fd64aafa9f2881daf6d8c9b42b2c19d869",
    "experiments/v9b_round5/run.py": "728e6edf17d8c0ffbb34def00680d02c0bd9b64a3f76b17e5d70065817c90ce9",
    "experiments/v9b_round5/scope.py": "2a7084491cb2fe8ea61347757cd65397a065df20f800c066eb7809b7afa01d0b",
    "experiments/v9b_round6/__init__.py": "44c4a78864cac3dffec3cffecc8d7b060a853727d0ebc33ee60f98a9e7c20951",
    "experiments/v9b_round6/lineage.py": "225ba1d7cbe12e3f34adb9d12d86f0587f33eb03851193d1aff4b67a41ebc804",
    "experiments/v9b_round8/__init__.py": "31db9ff5af62eb64e1fc942e38ba2213227389afe471c297da67da882bb3fe5b",
    "experiments/v9b_round8/boundary.py": "359301eed5c93e57a231dd2710dedb2695aa23c3ccf1903aec132c3cf9339163",
    "experiments/v9b_round8/capacity.py": "be14220725eef1ade42e5907c4a9cf314035f8e9326209027d60d9758ee75694",
    "experiments/v9b_round8/engine.py": "18b501d372674816758baaafa37e07c03c94ed24d0c1c2055661c2239871dc4c",
    "experiments/v9b_round8/hybrid_moments.py": "b4e88ae413bd9c81274116682d54fc76e7fe8f160f446894a3cd55cb3a97ef7c",
    "experiments/v9b_round8/native.py": "04eead58da6c5b5ac059ac752207cf22cd4f117c28cd9a81d4a8a3db1fefef10",
    "experiments/v9b_round8/notebook.py": "4deceb6a207cc91ddce58d03034f92dd763d7722612ce05a16f395c3e4e327b0",
    "experiments/v9b_round8/private_cpu.py": "2c71ed419f19aa1d2d5bfb14af8a301b1e83e92699633ed733bf7b71d4d54ebb",
    "experiments/v9b_round8/profile.py": "58b9b17cbf6ed1cd09507f063b4fd43004e5cb81bc916339ea2dde397e9c3c52",
    "experiments/v9b_round8/qualification.py": "5c07325d15555e8f1cb47d4f5dc08181e11254a0922596c28bf7247026e5232a",
    "experiments/v9b_round8/rehearsal.py": "09188b318e76fedf3478dd63e32c2851cb216b7d79d05479ee9c9fea588f1934",
    "experiments/v9b_round8/reuse.py": "7bab42aadaba18bbbeb27fc905d2719dbea72828a4b80a1822d5d16f8fa2eb6f",
    "experiments/v9b_round8/stream.py": "46b2964f9163fe8c523ef9f1b1fa364d47afeb173a87dabcf0aa1dc56f54e74f",
    "vincent/__init__.py": "7a9d5c5b0d3f9d206dd1cadd867626a6163c54c7ddbd9b020cb03bc0d3be7b42",
    "vincent/fusion_research/__init__.py": "318639758c02207ead66cd952d97d33a47bad7e86cb32fd6245adbaef0164bc1",
    "vincent/fusion_research/quant_adapters.py": "aa8096bd6f2882c212931ce13c356d3d73ed969fa0c2f6040f32ffbee202106f",
    "vincent/neural_fusion/__init__.py": "6cd0cd494bc0933f6ec7050b6e1f15f9d44dd494c020e72ec5b8dc1d86abc6b3",
    "vincent/neural_fusion/arithmetic_continuation.py": "6ff211b4f260f940bc4c9a79f11bcfbdca670aee7fb42452c268657d5f43e649",
    "vincent/neural_fusion/build_trading_corpus.py": "775a22fe89e892b36e067dc7ef5acb27b3d58db467067d6bdb59815c98a4efe4",
    "vincent/neural_fusion/expanded_fusion.py": "d4e26f81cdbe550e29848f4b29aeeeead3150d726aedc15786ed0d3caab3b777",
    "vincent/neural_fusion/kimi_situ_expansion.py": "813a42335b89facaf2f80330f853373f078d2a8e11347ea0267ee53a002b28d7",
    "vincent/neural_fusion/paired_checkpoint_eval.py": "6aeaacb4bf7f4b147fd8da8da6570c332cb51eac2b36670505e81be2c2479fde",
    "vincent/neural_fusion/structured_arithmetic.py": "7538087fca155e331044aa6363553772a900e7f600239ce7aa21209acf62b07d",
    "vincent/neural_fusion/vincent_native/__init__.py": "6dfcf01206b38ef1c82637a845e7e543845ad5e8cd4000da291f9f657da34b7f",
    "vincent/neural_fusion/vincent_native/alignment_and_compression.py": "93243ada5661f8f48276e5dde7b982d067617cd8899c9608ad6d8ab701591af1",
    "vincent/neural_fusion/vincent_native/architecture.py": "20680eafae5bac3f3366f28d7822e62d417808160f9f1c6f67dbc6b04d0fd407",
    "vincent/neural_fusion/vincent_native/functional_verification.py": "61d0025bdc90381e895590763bbc7c9208cb384a497f872a50466b04a52b5641",
    "vincent/neural_fusion/vincent_native/generated_references.py": "b0bb98bbacb4f5d2a80fa3a75801bd17fddeaca6592350d95fa9946f9c672e9c",
    "vincent/neural_fusion/vincent_native/pilot_acceptance.py": "ace0474b8c967adeda57544ab8034ae8c0b0ee2a6788dd84231d903046bff283",
    "vincent/neural_fusion/vincent_native/rights_and_sources.py": "259d7a2590947ba6398d63656adc46dc2b708da61d1e21201c9ed68ab7268502",
    "vincent/neural_fusion/vincent_native/tokenizer.py": "3c908d33a4abd3adfe7e1b08f590d01748d7ab042c1dc2f5e9b54252beb943de",
    "vincent/neural_fusion/vincent_native/training_and_datasets.py": "5547e4e9983d8c6f12a4341b41cf05554380b227744d2e19a1189903c189a690",
    "vincent/neural_fusion/vincent_native/unify_pipeline.py": "cd00d993bbf7e0d29a78078a18d8bf96734d6244bb9beefe5d8a708cf74f9026",
}
started = time.monotonic()
metrics = dict(stage='SOURCE',promotion_allowed=False,persistent_candidate=False,
               acceptance_opened=False,scientific_admission=False,matched=False)

def guard():
    if time.monotonic()-started>2300:
        raise TimeoutError('bounded application')

try:
    if 'GITHUB_ACTIONS' in os.environ or os.getenv('VINCENT_CPU_PROFILE')=='github-public':
        raise PermissionError('private CPU worker required')
    root = next(p for p in (Path.cwd(),*Path.cwd().parents)
                if (p/'experiments/v9b_round8/private_cpu.py').is_file())
    for name,expected in PINS.items():
        p = root/name
        if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(root.resolve()):
            raise ValueError('source path')
        if hashlib.sha256(p.read_bytes()).hexdigest()!=expected:
            raise ValueError('source integrity')
    metrics['verified_sources'] = len(PINS)
    sys.path.insert(0,str(root))
    from experiments.v9b_round8.private_cpu import execute
    protocol = hashlib.sha256(json.dumps(['r8-a-1',PINS],sort_keys=True).encode()).hexdigest()
    status = execute(protocol,guard,metrics)
except Exception as exc:
    status = 'R8_A_HOLD_'+metrics['stage']+'_'+type(exc).__name__
    metrics['matched'] = False
metrics.update(elapsed_s=time.monotonic()-started,
               peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
result = dict(status=status,execution_device='cpu',promotion_allowed=False,quality_claim_allowed=False,
              quality_gate=dict(status=status,result=metrics))
dbutils.notebook.exit(json.dumps(result,allow_nan=False,sort_keys=True))
