rule all:
    input:
        "results/cleaned_concrete.csv",
        "results/summary_stats.csv",
        "results/data_metadata.json",
        "results/stats_results.json",
        "results/fig1_eda_stats.pdf",
        "results/physics_results.json",
        "results/fig2_abrams_law.pdf",
        "results/fig3_hydration_ode.pdf",
        "results/model_comparison.csv",
        "results/fig4_model_comparison.pdf",


rule prepare_data:
    input:
        raw="data/Concrete_Data.csv",
        script="src/data_prep.py",
    output:
        clean="results/cleaned_concrete.csv",
        summary="results/summary_stats.csv",
        meta="results/data_metadata.json",
    shell:
        "python {input.script} --input {input.raw} "
        "--out-csv {output.clean} --out-summary {output.summary} --out-meta {output.meta}"

        
rule run_stats:
    input:
        data="results/cleaned_concrete.csv",
        script="src/analysis_stats.py",
    output:
        metrics="results/stats_results.json",
        fig="results/fig1_eda_stats.pdf",
    shell:
        "python {input.script} --input {input.data} "
        "--out-json {output.metrics} --out-fig {output.fig}"


rule run_physics:
    input:
        data="results/cleaned_concrete.csv",
        script="src/analysis_physics.py",
    output:
        metrics="results/physics_results.json",
        fig_abrams="results/fig2_abrams_law.pdf",
        fig_ode="results/fig3_hydration_ode.pdf",
    shell:
        "python {input.script} --input {input.data} "
        "--out-json {output.metrics} "
        "--out-abrams-fig {output.fig_abrams} "
        "--out-ode-fig {output.fig_ode}"


rule run_ml:
    input:
        data="results/cleaned_concrete.csv",
        script="src/analysis_ml.py",
    output:
        table="results/model_comparison.csv",
        fig="results/fig4_model_comparison.pdf",
    shell:
        "python {input.script} --input {input.data} "
        "--out-csv {output.table} --out-fig {output.fig}"