"""Render the report and insight agent using native Streamlit elements."""
import json

import pandas as pd
import streamlit as st


def render_agent4_results(result):
    st.header('6. Agent 4 - Report and insights')
    if not result:
        st.info('Run the analysis to generate a business report.')
        return
    status = result.get('status', 'error')
    if status == 'skipped':
        for warning in result.get('warnings', []):
            st.info(str(warning))
        return
    if status == 'error':
        st.error(result.get('error_message') or 'Agent 4 could not generate a report.')
        return
    label = 'AI report' if result.get('generation_mode') == 'llm' else 'Computed evidence summary'
    st.caption(f"Report status: {status.title()} · {label}")
    if status == 'partial':
        st.warning('This report covers completed analytical steps only. Review the limitations before acting on it.')
    for warning in result.get('warnings', []):
        st.warning(str(warning))
    st.subheader(result.get('title', 'Business analysis report'))
    st.markdown(result.get('executive_summary', ''))
    st.subheader('Key findings')
    for finding in result.get('key_findings', []):
        with st.expander(f"{finding['finding_id']} - {finding['title']}"):
            st.markdown(finding['description'])
            for evidence in finding.get('supporting_evidence', []):
                st.markdown(f'- {evidence}')
            if finding.get('evidence_ids'):
                st.caption('Evidence: ' + ', '.join(finding['evidence_ids']))
    insights = result.get('business_insights', [])
    if insights:
        st.subheader('Business insights')
        for insight in insights:
            st.markdown(f"**{insight['title']}**")
            st.markdown(insight['business_impact'])
    recommendations = result.get('recommendations', [])
    if recommendations:
        st.subheader('Proposed recommendations')
        st.dataframe(pd.DataFrame([
            {'Action': item['action'], 'Priority': item['priority'], 'Owner': item['target_stakeholder'],
             'Timeframe': item['timeframe'], 'Expected outcome': item['expected_outcome']}
            for item in recommendations
        ]), hide_index=True, alt='Proposed business actions, priorities, owners and timeframes')
    caveats = result.get('limitations_and_caveats', [])
    if caveats:
        with st.expander('Limitations and caveats', expanded=status == 'partial'):
            for caveat in caveats:
                st.markdown(f'- {caveat}')
    if result.get('markdown_report'):
        with st.expander('Full report'):
            st.markdown(result['markdown_report'])
        st.download_button('Download report (Markdown)', result['markdown_report'],
                           file_name='datapilot_report.md', mime='text/markdown',
                           key='agent4_markdown_download', on_click='ignore')
    st.download_button('Download structured report (JSON)', json.dumps(result, indent=2, allow_nan=False),
                       file_name='datapilot_report.json', mime='application/json',
                       key='agent4_json_download', on_click='ignore')
