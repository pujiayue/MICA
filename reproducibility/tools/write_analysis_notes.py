"""Render the complete Markdown appendices from the archived paired statistics."""
from analyze import OUT
from release_tables import read

DOCS = OUT.parent
CATEGORIES = {
    'incomplete_or_incorrect_semantics': '语义错误或修复不完整',
    'invalid_code_or_dependency': '代码有效性或依赖错误',
    'mixed': '多类证据共现',
    'tool_invocation_or_edit_application': '工具调用或编辑落地错误',
    'unattributed': '无有效归因',
    'unclassified': '有诊断，未归类',
    'wrong_target_or_context': '目标或上下文错误',
    'verification_or_premature_finish': '验证不足或提前结束',
}
ARMS = {'mi_skills': 'MI + Skills', 'mi_only': 'MI-only', 'skills_only': 'Skills-only',
        'llm_only': 'LLM-only', 'threshold020': '完整组 0.20', 'threshold040': '完整组 0.40'}
BACKENDS = {'agentracer': 'AgentTracer', 'llmjudge': 'LLM-as-Judge'}


def render(name, header, rows):
    table = '\n'.join('| ' + ' | '.join(str(value) for value in row) + ' |'
                     for row in (header, ['---'] * len(header), *rows))
    template = DOCS / 'tools' / 'templates' / f'{name}.md'
    text = template.read_text(encoding='utf-8')
    assert text.count('{{TABLE}}') == 1
    (DOCS / f'{name}.md').write_text(text.replace('{{TABLE}}', table), encoding='utf-8')


if __name__ == '__main__':
    render('ERROR_TYPE_GAINS',
           ['定位器', '设置', '错误类型', '有效配对/该类目标', '纯定位通过', '方法通过', '新增通过', '转为未通过', '净增 pp'],
           [[BACKENDS[r['backend']], ARMS[r['arm']], CATEGORIES[r['error_type']],
             f"{r['pairs']}/{r['target']}", r['control_resolved'], r['mica_resolved'],
             r['recovered'], r['regressed'], f"{float(r['delta_pp']):+.2f}" if r['delta_pp'] else '—']
            for r in read('error_type_gain')])
    render('RUNTIME_OVERHEAD',
           ['定位器', '设置', '匹配样本', '有效配对', '对照均值 s', '方法均值 s',
            '平均增量 s', '配对增量中位数 s', '相对增加'],
           [[BACKENDS[r['backend']], ARMS[r['arm']],
             '相同实际轮数' if r['same_round_only'] == 'True' else '全部',
             f"{r['pairs']}/{r['target']}",
             *(f"{float(r[k]):.2f}" for k in ('control_mean_s', 'mica_mean_s')),
             *(f"{float(r[k]):+.2f}" for k in ('mean_delta_s', 'median_delta_s')),
             f"{float(r['increase_pct']):+.2f}%"] for r in read('runtime_overhead')])
