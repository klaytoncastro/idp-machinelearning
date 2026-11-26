"""Laboratório de XAI: Random Forest + SHAP + LIME.

Execute: python xai_lab.py
Resultados em: resultados/
Dataset Wine (scikit-learn), sem download externo.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

PASTA = Path(__file__).resolve().parent / "resultados"
PASTA.mkdir(exist_ok=True)
SEMENTE = 42
INDICE_EXEMPLO = 0  # Altere para 1, 2, 3... na Tarefa 5.


def preparar_modelo():
    dados = load_wine(as_frame=True)
    X = dados.data
    y = dados.target
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEMENTE
    )
    modelo = RandomForestClassifier(
        n_estimators=120, random_state=SEMENTE, n_jobs=-1
    )
    modelo.fit(X_treino, y_treino)
    predicoes = modelo.predict(X_teste)
    print("\n=== AVALIACAO DO MODELO ===")
    print(f"Acuracia no teste: {accuracy_score(y_teste, predicoes):.3f}")
    print(classification_report(y_teste, predicoes, target_names=dados.target_names))
    print("Matriz de confusao:\n", confusion_matrix(y_teste, predicoes))
    return dados, X_treino, X_teste, modelo


def explicar_com_shap(modelo, X_teste, classe, indice):
    import shap

    # Apenas parte dos exemplos de teste, para tornar a aula rápida.
    # O exemplo selecionado fica na primeira linha; as demais compõem a visão global.
    X_amostra = pd.concat([
        X_teste.iloc[[indice]],
        X_teste.drop(index=X_teste.index[indice]).iloc[:29],
    ])
    explicacoes = shap.TreeExplainer(modelo)(X_amostra)
    if len(explicacoes.shape) == 3:
        # Modelo multiclasse: seleciona a mesma classe nos gráficos global e local.
        explicacoes = explicacoes[:, :, classe]

    shap.plots.bar(explicacoes, max_display=10, show=False)
    plt.tight_layout()
    plt.savefig(PASTA / "shap_global.png", dpi=160, bbox_inches="tight")
    plt.close("all")

    shap.plots.waterfall(explicacoes[0], max_display=10, show=False)
    plt.tight_layout()
    plt.savefig(PASTA / "shap_local.png", dpi=160, bbox_inches="tight")
    plt.close("all")
    print("SHAP: gerados shap_global.png e shap_local.png")


def explicar_com_lime(dados, X_treino, exemplo, modelo, classe):
    from lime.lime_tabular import LimeTabularExplainer

    explicador = LimeTabularExplainer(
        training_data=X_treino.to_numpy(),
        feature_names=X_treino.columns.tolist(),
        class_names=[str(x) for x in dados.target_names],
        mode="classification",
        discretize_continuous=True,
        random_state=SEMENTE,
    )
    explicacao = explicador.explain_instance(
        data_row=exemplo.iloc[0].to_numpy(),
        predict_fn=modelo.predict_proba,
        num_features=10,
        num_samples=2000,
        labels=(classe,),
    )
    explicacao.save_to_file(str(PASTA / "lime_local.html"))
    fig = explicacao.as_pyplot_figure(label=classe)
    fig.savefig(PASTA / "lime_local.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("LIME: gerados lime_local.html e lime_local.png")
    print("\n=== LIME: PESOS LOCAIS ===")
    for atributo, peso in explicacao.as_list(label=classe):
        print(f"{atributo:<45} {peso:+.4f}")


def main():
    dados, X_treino, X_teste, modelo = preparar_modelo()
    exemplo = X_teste.iloc[[INDICE_EXEMPLO]]
    classe = int(modelo.predict(exemplo)[0])
    probabilidades = modelo.predict_proba(exemplo)[0]
    print("\n=== EXEMPLO EXPLICADO ===")
    print(f"Indice do exemplo: {X_teste.index[INDICE_EXEMPLO]}")
    print(f"Classe prevista: {dados.target_names[classe]}")
    print("Probabilidades:", dict(zip(dados.target_names, np.round(probabilidades, 4))))
    print("Atributos do exemplo:\n", exemplo.to_string(index=False))
    explicar_com_shap(modelo, X_teste, classe, INDICE_EXEMPLO)
    explicar_com_lime(dados, X_treino, exemplo, modelo, classe)
    print(f"\nArquivos disponíveis em: {PASTA}")


if __name__ == "__main__":
    main()
