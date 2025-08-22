# -*- coding: utf-8 -*-
"""
App Streamlit - Allocation RH (PLNE) 
------------------------------------
1 -
  * Variables : d_ij (Integer, heures) et S_i (Binary)
  * Objectif : min Σ_i Σ_j C_i * (1+R_i) * d_ij
  * Couverture tâche : Σ_i d_ij / L_ij ≥ T_j     (L_ij = latence)
  * Bornes min/max par collaborateur : D_min_i * semaines * S_i ≤ Σ_j d_ij ≤ D_max_i * semaines * S_i
  * Budget : Σ_i Σ_j C_i * (1+R_i) * d_ij ≤ budget

2 - jauge Plotly, tableaux & graphiques, légendes explicatives.

"""

import streamlit as st
import pandas as pd
import numpy as np
from pulp import LpProblem, LpMinimize, LpVariable, lpSum, LpStatus, value
import plotly.express as px
import plotly.graph_objects as go


st.set_page_config(page_title="Optimisation RH", layout="wide")
st.title("🔧 Optimisation des Ressources Humaines pour Projet Numérique")


st.sidebar.header("📂 Données")
uploaded_file = st.sidebar.file_uploader(
    "Uploader un Excel avec 3 feuilles : Collaborateurs, Taches, Latence",
    type=["xlsx"]
)
budget = st.sidebar.number_input("💰 Budget total disponible (€)", min_value=1000, value=10000, step=500)
semaines = st.sidebar.number_input("📆 Nombre de semaines dans le cycle", min_value=1, value=5)

st.sidebar.markdown("---")
st.sidebar.markdown("**Format attendu :**")
st.sidebar.markdown("- **Collaborateurs** : ID, Cout_horaire, Rebut, Disponibilite_min, Disponibilite_max")
st.sidebar.markdown("- **Taches** : ID, Duree")
st.sidebar.markdown("- **Latence** : index=ID collaborateurs, colonnes=ID tâches, valeurs L_ij∈(0;1]")


if uploaded_file is None:
    st.info("📤 Merci d’uploader le fichier Excel (3 feuilles : Collaborateurs, Taches, Latence).")
    st.stop()

# Lecture des données
try:
    collaborateurs = pd.read_excel(uploaded_file, sheet_name="Collaborateurs")
    taches_df = pd.read_excel(uploaded_file, sheet_name="Taches")
    latence_df = pd.read_excel(uploaded_file, sheet_name="Latence", index_col=0)
except Exception as e:
    st.error(f"Erreur lors de la lecture de l’Excel : {e}")
    st.stop()

# Validations minimales
required_cols_collab = {"ID", "Cout_horaire", "Rebut", "Disponibilite_min", "Disponibilite_max"}
required_cols_taches = {"ID", "Duree"}
if not required_cols_collab.issubset(set(collaborateurs.columns)):
    st.error(f"Feuille 'Collaborateurs' invalide. Colonnes requises : {required_cols_collab}")
    st.stop()
if not required_cols_taches.issubset(set(taches_df.columns)):
    st.error(f"Feuille 'Taches' invalide. Colonnes requises : {required_cols_taches}")
    st.stop()
if set(taches_df["ID"]).difference(latence_df.columns):
    st.warning("⚠️ Certaines tâches n’ont pas de colonne de latence. Vérifie la feuille 'Latence'.")

# Dictionnaires pour le modèle
personnes = collaborateurs["ID"].tolist()
taches_list = taches_df["ID"].tolist()
C = collaborateurs.set_index("ID")["Cout_horaire"].to_dict()
R = collaborateurs.set_index("ID")["Rebut"].to_dict()
D_min = collaborateurs.set_index("ID")["Disponibilite_min"].to_dict()
D_max = collaborateurs.set_index("ID")["Disponibilite_max"].to_dict()
T = taches_df.set_index("ID")["Duree"].to_dict()
L = latence_df.to_dict(orient="index")  # L[i][j] = latence

# Rappel visuel des paramètres
with st.expander("ℹ️ Rappel des paramètres chargés", expanded=False):
    st.write("**Collaborateurs (aperçu)**")
    st.dataframe(collaborateurs, use_container_width=True, height=220)
    st.write("**Tâches (aperçu)**")
    st.dataframe(taches_df, use_container_width=True, height=180)
    st.write("**Latence L_ij (aperçu)**")
    st.dataframe(latence_df, use_container_width=True, height=220)

#  OPTIMISATION (formulation originale) 
if st.button("🚀 Lancer l'optimisation"):
    # Durée du cycle en semaines 
    duree_semaines = int(semaines)

    # Création du problème
    prob = LpProblem("Allocation_Optimale_RH", LpMinimize)

    # Variables de décision :
    # - d_ij : heures affectées du collaborateur i à la tâche j (entier ≥ 0)
    # - S_i  : binaire (1 si le collaborateur i est "staffé", 0 sinon)
    d_vars = {(i, j): LpVariable(f"d_{i}_{j}", lowBound=0, cat="Integer")
              for i in personnes for j in taches_list}
    S_vars = {i: LpVariable(f"S_{i}", cat="Binary") for i in personnes}

    #  Fonction Objectif : Min Σ_i Σ_j C_i * (1 + R_i) * d_ij
    prob += lpSum(C[i] * (1 + R[i]) * d_vars[i, j] for i in personnes for j in taches_list)

    # Contraintes de couverture des tâches : Σ_i d_ij / L_ij ≥ T_j
    #  on évite la division par zéro si jamais une cellule L_ij = 0 par erreur.
    EPS = 1e-6
    for j in taches_list:
        prob += lpSum(d_vars[i, j] / max(L[i][j], EPS) for i in personnes) >= T[j]

    # Contraintes de disponibilité Min/Max par collaborateur i (pondérées par S_i)
    for i in personnes:
        prob += lpSum(d_vars[i, j] for j in taches_list) >= D_min[i] * S_vars[i] * duree_semaines
        prob += lpSum(d_vars[i, j] for j in taches_list) <= D_max[i] * S_vars[i] * duree_semaines

    #  Contrainte de budget : Σ_i Σ_j C_i * (1 + R_i) * d_ij ≤ budget
    prob += lpSum(C[i] * (1 + R[i]) * d_vars[i, j] for i in personnes for j in taches_list) <= budget

    # Résolution
    prob.solve()

    # Statut & coût
    status = LpStatus[prob.status]
    cout_total = float(value(prob.objective)) if prob.status in [1, 2] else 0.0  # 1=Optimal, 2=Feasible

    st.subheader(f"📌 Statut : {status}")
    st.markdown(f"**💰 Budget total disponible :** {budget:,.2f} €")
    st.markdown(f"**💵 Coût total estimé (solution trouvée) :** {cout_total:,.2f} €")

    # Jauge Plotly (coût vs budget)
    max_axis = max(budget, cout_total) * 1.15
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[budget], y=["Budget"], orientation="h",
        marker=dict(color="rgba(200,200,200,0.35)"), name="Budget max"
    ))
    fig.add_trace(go.Bar(
        x=[cout_total], y=["Budget"], orientation="h",
        marker=dict(color="rgba(200,80,80,0.85)"), name="Coût optimisé"
    ))
    fig.update_layout(
        barmode="overlay", height=120, xaxis=dict(range=[0, max_axis]),
        legend_orientation="h", legend_y=-0.35,
        margin=dict(l=40, r=20, t=10, b=40)
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption("📊 **Interprétation** : la barre rouge montre le coût optimisé. Si elle dépasse la barre grise, le budget est insuffisant.")

    #  Extraction des résultats 
    # Tableau des affectations (heures > 0.01) + tag "Staffé" via S_i
    resultats = []
    for (i, j), var in d_vars.items():
        h = var.varValue
        if h and h > 0.01:
            s = S_vars[i].varValue if i in S_vars else 0
            resultats.append({
                "Collaborateur": i,
                "Tâche": j,
                "Heures affectées": round(h, 2),
                "Latence L_ij": L[i][j],
                "Coût (i,j)": round(h * C[i] * (1 + R[i]), 2),
                "Staffé": "Oui" if s and s > 0.5 else "Non"
            })
    df_resultats = pd.DataFrame(resultats)

    #  Affichages selon statut  #
    if status == "Infeasible":
        st.error("❌ La solution est **infaisable** avec les paramètres actuels.")
        st.caption("👉 Causes fréquentes : budget trop serré, D_min trop élevées, D_max trop faibles, L_ij trop faibles pour couvrir T_j.")

        if df_resultats.empty:
            st.info("Aucune heure > 0.01 n’a pu être allouée. Révisez vos paramètres.")
        else:
            st.markdown("### 📋 Affectations partielles obtenues (pour analyse)")
            st.dataframe(
                df_resultats[["Collaborateur","Tâche","Heures affectées","Latence L_ij","Coût (i,j)","Staffé"]],
                use_container_width=True
            )
            st.caption("Ces affectations ne suffisent pas à satisfaire toutes les contraintes, mais aident à comprendre où part le budget.")

        # Graphiques partiels (si on a au moins des heures)
        df_actifs_partiel = df_resultats[df_resultats["Staffé"] == "Oui"]
        if not df_actifs_partiel.empty:
            st.subheader("📊 Coût par collaborateur (affectations partielles)")
            fig1 = px.bar(
                df_actifs_partiel.groupby("Collaborateur")["Coût (i,j)"].sum().reset_index(),
                x="Collaborateur", y="Coût (i,j)", text_auto=".2s", color="Collaborateur"
            )
            st.plotly_chart(fig1, use_container_width=True)
            st.caption("Chaque barre représente le coût total affecté au collaborateur dans l’allocation partielle.")

            st.subheader("⏱️ Heures par tâche (affectations partielles)")
            fig2 = px.bar(
                df_actifs_partiel.groupby("Tâche")["Heures affectées"].sum().reset_index(),
                x="Tâche", y="Heures affectées", text_auto=".2s", color="Tâche"
            )
            st.plotly_chart(fig2, use_container_width=True)
            st.caption("Somme des heures (brutes) affectées par tâche dans l’allocation partielle.")

    else:
        #  Cas FAISABLE 
        if df_resultats.empty:
            st.info("La solution est faisable, mais aucune heure > 0.01 n’a été allouée (vérifie tes données).")
        else:
            st.markdown("### ✅ Affectations optimisées (solution du modèle)")
            st.dataframe(
                df_resultats[
                    ["Collaborateur","Tâche","Heures affectées","Latence L_ij","Coût (i,j)","Staffé"]
                ].sort_values(["Staffé","Collaborateur","Tâche"], ascending=[False, True, True]),
                use_container_width=True
            )
            st.caption("Un collaborateur est **Staffé=Oui** si S_i=1 dans le modèle (il est effectivement utilisé dans le cycle).")

            # Graphiques (sur les staffés uniquement)
            df_actifs = df_resultats[df_resultats["Staffé"] == "Oui"]

            # 1) Coût total par collaborateur
            st.subheader("📊 Coût total par collaborateur ")
            fig1 = px.bar(
                df_actifs.groupby("Collaborateur")["Coût (i,j)"].sum().reset_index(),
                x="Collaborateur", y="Coût (i,j)", text_auto=".2s", color="Collaborateur"
            )
            st.plotly_chart(fig1, use_container_width=True)
            st.caption("Chaque barre = somme des coûts alloués au collaborateur, calculés comme C_i×(1+R_i)×heures.")

            # 2) Heures affectées par tâche (global)
            st.subheader("⏱️ Heures affectées par tâche ")
            fig2 = px.bar(
                df_actifs.groupby("Tâche")["Heures affectées"].sum().reset_index(),
                x="Tâche", y="Heures affectées", text_auto=".2s", color="Tâche"
            )
            st.plotly_chart(fig2, use_container_width=True)
            st.caption("Total des heures (brutes) allouées par tâche. La contrainte de couverture utilise Σ_i d_ij / L_ij ≥ T_j.")

            # 3) Répartition du coût par tâche (camembert)
            st.subheader("🧩 Répartition du coût par tâche ")
            fig3 = px.pie(
                df_actifs, values="Coût (i,j)", names="Tâche", hole=0.3
            )
            st.plotly_chart(fig3, use_container_width=True)
            st.caption("Part de chaque tâche dans le coût total, utile pour voir les postes les plus coûteux.")

            # 4) Détail hiérarchique heures par collaborateur & tâche (sunburst)
            st.subheader("🌞 Détail des heures par collaborateur et par tâche ")
            fig4 = px.sunburst(
                df_actifs, path=["Collaborateur", "Tâche"], values="Heures affectées"
            )
            st.plotly_chart(fig4, use_container_width=True)
            st.caption("Navigation hiérarchique : on voit quelles tâches consomment le plus d’heures chez chaque collaborateur.")
