"""Construct the same learned spatial ODE used to train the 74-demonstration checkpoint."""
import sys
from catalog import WORK, digest


def build_policy(stats, config):
    train = WORK/'offline_diagnostics/b1_spatial74_20261202'
    if digest(train/'spatial74_policy.py') != 'e39ab68703d9b1dfa1c7f96ff3ac12acfc068dd98dd2ae01b03d5907ffbcf7b4':
        raise ValueError('74 条训练网络代码摘要不符')
    if digest(train/'code/ode_policy_adapter.py') != '6eb8d8c2972266c7cb2ee7d93bdbca76303e4ccc8e50754d834d34e76432cb21':
        raise ValueError('训练时 ODE 积分器摘要不符')
    sys.path[:0] = [str(train), str(train/'code')]
    from spatial74_policy import build_spatial_policy
    return build_spatial_policy(stats, config)
