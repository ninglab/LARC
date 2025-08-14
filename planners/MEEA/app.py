import streamlit as st
import os
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem import AllChem
from argparse import ArgumentParser
import json
from meea_constrained import main as larc_claude_main
from meea_constrained_mistral import main as larc_mistral_main

st.set_page_config(
    page_title="LARC",
    layout="wide")

st.title("LARC - Language Agentic framework for Retrosynthesis planning under Constraints")
# collapsible sidebar for settings
with st.sidebar:
    st.sidebar.header("Settings")
    with st.expander("Basic Settings", expanded=True):
        st.selectbox(
            "Select the base LLM model:",
            # options=["Mistral Nemo 12B", "Claude 3.5 Sonnet", "Debug Output"],
            options=["Mistral Nemo 12B", "Claude 3.5 Sonnet"],
            index=0,
            key="model",
            help="Select the base LLM model to use for LARC.",
            disabled=st.session_state.get("disabled", False)
        )
    with st.expander("API Keys", expanded=False):
        hf = os.environ.get("HF_TOKEN", None)
        anthro = os.environ.get("ANTHROPIC_API_KEY", None)
        hf = st.text_input("Huggingface API Token", key="hf_token", placeholder="HF_", value=hf, disabled=st.session_state.get("disabled", False))
        st.info("You must supply a huggingface token with access to the `mistralai/Mistral-Nemo-Instruct-2407` to use LARC with Mistral as the base LLM.")
        anthro = st.text_input("Anthropic API Key", key="anthropic_key", placeholder="sk-ant-...", value=anthro, disabled=st.session_state.get("disabled", False))
        st.info("You must supply an Anthropic API key to use LARC with Claude as the base LLM.")
        if hf:
            os.environ["HF_TOKEN"] = hf
        if anthro:
            os.environ["ANTHROPIC_API_KEY"] = anthro
    with st.expander("Advanced Settings", expanded=False):
        st.number_input("Constraint Weight", key="weight", min_value=0.0, max_value=10.0, value=st.session_state.get("weight", 2.0), step=0.1, disabled=st.session_state.get("disabled", False),
            help="Set the weight for the constraint in the retrosynthesis prompt. The default value is 2.0.")
        st.number_input("MEEA* K_MCTS", key="kmcts", min_value=1, max_value=100, value=st.session_state.get("kmcts", 5), step=1, disabled=st.session_state.get("disabled", False),
            help="Set the K_MCTS parameter for the adapted MEEA* algorithm. The default value is 5.")

# create a user input area
t1, t2 = st.tabs(["Structured Constraint Input", "Freeform Constraint Input"])
prompt = ""
with t1:
    st.header("Input")
    c1, c2 = st.columns(2)
    mol = None
    with c1:
        product = st.text_input("Enter the target molecule (product):", placeholder="", disabled=st.session_state.get("disabled", False))
        mol = Chem.MolFromSmiles(product)
        if mol is None or product == "":
            st.error("Invalid SMILES string for the product. Please enter a valid SMILES string.")
        else:
            product = Chem.MolToSmiles(mol, isomericSmiles=True)
            st.success(f"Valid SMILES for product: {product}")
            prompt = f"Synthesize `{product}` "
            constraint = st.radio("Select the type of constraint:", 
                options=["Avoid carcinogens", "Avoid pyrophoric compounds", "Avoid specific compound"],
                disabled=st.session_state.get("disabled", False)
            )
            if constraint == "Avoid specific compound":
                specific_compounds = st.text_input("Enter specific compound to avoid:", disabled=st.session_state.get("disabled", False))
                mol2 = Chem.MolFromSmiles(specific_compounds)
                if mol2 is None or specific_compounds == "":
                    st.error("Invalid SMILES string for the specific compound. Please enter a valid SMILES string.")
                else:
                    prompt += f"while avoiding `{specific_compounds}`."
            elif constraint == "Avoid pyrophoric compounds":
                prompt += "while avoiding pyrophoric or water-reactive compounds."
            elif constraint == "Avoid carcinogens":
                prompt += "while avoiding known or suspected carcinogens."
    with c2:
        if mol:
            st.image(Draw.MolToImage(mol, size=(300, 300), kekulize=True, wedgeBonds=True), caption="Product Molecule") 
        if mol and "while" in prompt:
            if st.button("Run LARC", key="run_larc"):
                # disable all the inputs
                st.session_state["prompt"] = prompt
                st.session_state["disabled"] = True

with t2:
    st.header("User Input")
    prompt = st.text_area("Enter your constrained retrosynthesis prompt here:", height=200, value=prompt, placeholder="E.g., 'Synthesize `SMILES` while avoiding known carcinogens.'", disabled=st.session_state.get("disabled", False))
    if st.button("Run LARC", key="run_larc_freeform"):
        # disable all the inputs
        st.session_state["disabled"] = True

if st.session_state.get("disabled", False):
    if st.session_state.get("prompt", "") == "":
        st.error("Please enter a valid prompt before running LARC.")
        st.session_state["disabled"] = False  # Re-enable inputs after processing
    else:
        with st.spinner("Running LARC...", show_time=True):
            ap = ArgumentParser()
            ap.add_argument("--name", "-n", type=str, help="Name of the experiment", default="manual")
            ap.add_argument("--weight", "-w", type=float, help="Overall weight of the system", default=1.0)
            ap.add_argument("--save_dir", "-s", type=str, help="Directory to save the results", default="./test")
            ap.add_argument("--simulations", "-k", type=int, help="Number of simulations", default=5)
            ap.add_argument("prompt", type=str, help="instructions of the experiment")
            args = ap.parse_args(["-n", "manual", "-w", str(st.session_state["weight"]), "-s", "./app-output", "-k", str(st.session_state["kmcts"]), st.session_state.get("prompt", "")])
            ans = None
            try:
                if st.session_state["model"] == "Claude 3.5 Sonnet":
                    ans = larc_claude_main(args)
                elif st.session_state["model"] == "Mistral Nemo 12B":
                    ans = larc_mistral_main(args)
                elif st.session_state["model"] == "Debug Output":
                    ans = {
                        "route": [[None, "CC(C)(C(=O)O)n1c(CO)nc2cnc(Br)cc21>>CC(C)(CO)n1c(CO)nc2cnc(Br)cc21", "CC(C)(C(=O)O)n1c(CO)nc2cnccc21.O=C1CCC(=O)N1Br>>CC(C)(C(=O)O)n1c(CO)nc2cnc(Br)cc21", "CCOC(=O)C(C)(C)n1c(CO)nc2cnccc21>>CC(C)(C(=O)O)n1c(CO)nc2cnccc21", "CCOC(=O)C(C)(C)n1c(COC(C)=O)nc2cnccc21>>CCOC(=O)C(C)(C)n1c(CO)nc2cnccc21", "CC(=O)OCC(=O)Cl.CCOC(=O)C(C)(C)Nc1ccncc1N>>CCOC(=O)C(C)(C)n1c(COC(C)=O)nc2cnccc21", "CCOC(=O)C(C)(C)Br.Nc1ccncc1N>>CCOC(=O)C(C)(C)Nc1ccncc1N"]]
                    }
                st.success("LARC completed a route!")
            except Exception as e:
                st.error(f"An error occurred while running LARC: {e}")
            st.session_state["disabled"] = False  # Re-enable inputs after processing
        if ans:
            st.header("Results")
            st.write("The retrosynthesis plan generated by LARC:")
            route = ans["route"][0][1:]
            for i, rxn in enumerate(route):
                rxnobj = AllChem.ReactionFromSmarts(rxn)
                st.image(Draw.ReactionToImage(rxnobj, subImgSize=(300, 300)), caption=f"Step {i+1}: {rxn}")
            st.download_button(
                label="Download Results",
                data=json.dumps(ans, indent=2),
                file_name="larc_results.json",
                mime="application/json",
                help="Download the route from this LARC run as a JSON file."
            )