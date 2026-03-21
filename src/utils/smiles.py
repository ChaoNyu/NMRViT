from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")


def canonicalize_smiles(smiles: str, strip_stereo: bool = False) -> str:
    """Return canonical SMILES or empty string if invalid."""
    if smiles is None:
        return ""
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception:
        return ""
    if mol is None:
        return ""
    if strip_stereo:
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    return Chem.MolToSmiles(mol, canonical=True)


def get_molecular_formula(smiles: str) -> str:
    """Return the molecular formula or empty string if invalid."""
    if smiles is None:
        return ""
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception:
        return ""
    if mol is None:
        return ""
    return rdMolDescriptors.CalcMolFormula(mol)
