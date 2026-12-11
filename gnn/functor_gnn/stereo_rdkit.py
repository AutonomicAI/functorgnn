"""Not a Contribution under Apache-2.0; proprietary to this session.

OPTIONAL independent RDKit reference. Core schemas/preparation do not import
RDKit. Molecules below are built from raw atom/bond/coordinate inputs with NO
copied local stereo tags; a second reference comes from independent @/@@ SMILES.
"""

VALIDATED_RDKIT_VERSIONS = ("2026.03.1",)
REFERENCE_VERSION = "independent-rdkit-tetrahedral-controls-v1"


class RDKitUnavailable(RuntimeError):
    pass


def _rdkit():
    try:
        import rdkit
        from rdkit import Chem
        from rdkit.Chem import rdCIPLabeler
    except ImportError as exc:
        raise RDKitUnavailable("Optional RDKit reference is missing; no independent agreement may be claimed.") from exc
    return rdkit, Chem, rdCIPLabeler


def geometry_reference(geometry, *, bond_order=None):
    from .molecular_geometry import MolecularState3D
    if type(geometry) is not MolecularState3D:
        raise ValueError("Raw explicit geometry, not assigned local stereo, required for independent reference.")
    rdkit, Chem, cip = _rdkit()
    molecule = Chem.RWMol()
    for atom in geometry.constitution.atoms:
        rd_atom = Chem.Atom(atom.symbol)
        rd_atom.SetFormalCharge(atom.formal_charge)
        rd_atom.SetIsAromatic(atom.aromatic)
        rd_atom.SetNoImplicit(True)
        molecule.AddAtom(rd_atom)
    kinds = dict(single=Chem.BondType.SINGLE, double=Chem.BondType.DOUBLE,
                 triple=Chem.BondType.TRIPLE, aromatic=Chem.BondType.AROMATIC)
    edges = tuple(range(len(geometry.constitution.bonds))) if bond_order is None else bond_order
    if type(edges) is not tuple or any(type(i) is not int for i in edges) or sorted(edges) != list(range(len(geometry.constitution.bonds))):
        raise ValueError("Complete explicit reference bond order required.")
    for i in edges:
        bond = geometry.constitution.bonds[i]
        molecule.AddBond(bond.source, bond.target, kinds[bond.kind])
    molecule = molecule.GetMol()
    Chem.SanitizeMol(molecule)
    conformer = Chem.Conformer(len(geometry.coordinates))
    conformer.Set3D(True)
    for i, xyz in enumerate(geometry.coordinates):
        conformer.SetAtomPosition(i, xyz)
    molecule.AddConformer(conformer)
    Chem.AssignStereochemistryFrom3D(molecule, replaceExistingTags=True)
    cip.AssignCIPLabels(molecule)
    centers = Chem.FindMolChiralCenters(molecule, force=True, includeUnassigned=True, includeCIP=True, useLegacyImplementation=False)
    return dict(reference_version=REFERENCE_VERSION, rdkit_version=rdkit.__version__,
                validated_version=rdkit.__version__ in VALIDATED_RDKIT_VERSIONS,
                centers=[dict(atom=i, assignment=label) for i, label in centers],
                isomeric_smiles=Chem.MolToSmiles(molecule, isomericSmiles=True),
                constitution_smiles=Chem.MolToSmiles(molecule, isomericSmiles=False))


def smiles_references():
    rdkit, Chem, cip = _rdkit()
    output = []
    for smiles in ("F[C@]([H])(Cl)Br", "F[C@@]([H])(Cl)Br"):
        parser = Chem.SmilesParserParams()
        parser.removeHs = False
        molecule = Chem.MolFromSmiles(smiles, parser)
        if molecule is None:
            raise ValueError("Independent reference SMILES failed to parse.")
        cip.AssignCIPLabels(molecule)
        output.append(dict(source_smiles=smiles,
                           centers=[dict(atom=i, assignment=label) for i, label in Chem.FindMolChiralCenters(
                               molecule, force=True, includeUnassigned=True, includeCIP=True, useLegacyImplementation=False)],
                           isomeric_smiles=Chem.MolToSmiles(molecule, isomericSmiles=True),
                           constitution_smiles=Chem.MolToSmiles(molecule, isomericSmiles=False)))
    return dict(reference_version=REFERENCE_VERSION, rdkit_version=rdkit.__version__,
                validated_version=rdkit.__version__ in VALIDATED_RDKIT_VERSIONS, molecules=output)
