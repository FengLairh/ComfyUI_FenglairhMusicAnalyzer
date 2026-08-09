import { app } from "../../../scripts/app.js";
import {
    repairLegacyWidgetValues,
    repairLegacyWorkflowData,
    repairSerializedWidgetValues,
} from "./widget_compat.js";

const NODE_TYPE = "FenglairhMusicAnalysisForLLM";
const CONFIGURE_PATCHED = Symbol.for(
    "Fenglairh.MusicAnalyzer.WidgetCompatibility.configurePatched",
);

app.registerExtension({
    name: "Fenglairh.MusicAnalyzer.WidgetCompatibility",

    beforeConfigureGraph(graphData) {
        const repaired = repairLegacyWorkflowData(graphData);
        if (repaired > 0) {
            console.info(
                `[Fenglairh Music Analyzer] Migrated ${repaired} legacy node(s).`,
            );
        }
    },

    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_TYPE || nodeType.prototype[CONFIGURE_PATCHED]) {
            return;
        }

        const originalConfigure = nodeType.prototype.configure;
        nodeType.prototype.configure = function (serializedNode) {
            repairSerializedWidgetValues(serializedNode?.widgets_values);
            return originalConfigure.apply(this, arguments);
        };
        nodeType.prototype[CONFIGURE_PATCHED] = true;
    },

    loadedGraphNode(node) {
        if (node.type !== NODE_TYPE && node.comfyClass !== NODE_TYPE) {
            return;
        }

        if (repairLegacyWidgetValues(node)) {
            console.info(
                `[Fenglairh Music Analyzer] Repaired legacy widget values on node ${node.id}.`,
            );
        }
    },
});
