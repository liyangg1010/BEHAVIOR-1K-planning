import networkx as nx
from omnigibson.robots import BaseRobot


class SceneGraphSerializer:
    """Converts a NetworkX scene graph from SceneGraphBuilder to structured text for VLM."""

    def __init__(self, include_positions=False):
        self._include_positions = include_positions

    def serialize(self, graph, object_scope):
        """Convert scene graph to structured text.

        Args:
            graph: NetworkX DiGraph from SceneGraphBuilder
            object_scope: dict mapping BDDL instance names to BDDLEntity objects

        Returns:
            str: Formatted text suitable for VLM prompt
        """
        # Build reverse lookup: simulator object -> BDDL name
        obj_to_bddl = {}
        for bddl_name, entity in object_scope.items():
            wrapped = entity.wrapped_obj if hasattr(entity, 'wrapped_obj') else entity
            obj_to_bddl[id(wrapped)] = bddl_name

        # Separate robot nodes from object nodes
        objects_lines = []
        robot_node = None
        for node in graph.nodes:
            if isinstance(node, BaseRobot):
                robot_node = node
                continue

            bddl_name = obj_to_bddl.get(id(node))
            if bddl_name is None:
                continue

            # Skip system entities (fluids etc.)
            if hasattr(node, 'category'):
                category = node.category
            else:
                category = bddl_name.split(".")[0].replace("_", " ")

            node_data = graph.nodes[node]
            states = node_data.get("states", {})

            states_str = ", ".join(f"{k}={v}" for k, v in states.items()) if states else ""
            line = f"- {bddl_name} (category: {category})"
            if states_str:
                line += f" [states: {states_str}]"

            if self._include_positions:
                pose = node_data.get("pose")
                if pose is not None:
                    try:
                        pos = pose[:3, 3].tolist()
                        line += f" [pos: ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})]"
                    except (IndexError, AttributeError):
                        pass

            objects_lines.append(line)

        # Build relations
        relations_lines = []
        for src, dst, edge_data in graph.edges(data=True):
            if isinstance(src, BaseRobot) or isinstance(dst, BaseRobot):
                continue

            src_name = obj_to_bddl.get(id(src))
            dst_name = obj_to_bddl.get(id(dst))
            if src_name is None or dst_name is None:
                continue

            states = edge_data.get("states", [])
            for state_name, value in states:
                if value:
                    relations_lines.append(f"- {src_name} {state_name} {dst_name}")

        # Robot holding status
        robot_status_lines = []
        if robot_node is not None:
            for arm_name in ["left", "right"]:
                attr_name = f"_ag_obj_in_hand"
                ag_dict = getattr(robot_node, attr_name, {})
                held_obj = ag_dict.get(arm_name)
                if held_obj is not None:
                    held_name = obj_to_bddl.get(id(held_obj), str(held_obj))
                    robot_status_lines.append(f"- {arm_name.capitalize()} hand: holding {held_name}")
                else:
                    robot_status_lines.append(f"- {arm_name.capitalize()} hand: empty")

        # Assemble output
        parts = ["=== SCENE STATE ===", ""]
        parts.append("OBJECTS:")
        parts.extend(objects_lines if objects_lines else ["- (none)"])
        parts.append("")
        parts.append("RELATIONS:")
        parts.extend(relations_lines if relations_lines else ["- (none)"])

        if robot_status_lines:
            parts.append("")
            parts.append("ROBOT STATUS:")
            parts.extend(robot_status_lines)

        return "\n".join(parts)
