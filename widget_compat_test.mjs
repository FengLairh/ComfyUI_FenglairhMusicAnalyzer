import assert from "node:assert/strict";

import {
    repairLegacyWidgetValues,
    repairLegacyWorkflowData,
    repairSerializedWidgetValues,
} from "./web/widget_compat.js";

const NODE_TYPE = "FenglairhMusicAnalysisForLLM";
const HEAD = ["local_h3_audio_drive", 0.5, 4.0, 6.0];

function graphWith(values, type = NODE_TYPE) {
    return {
        nodes: [{ type, widgets_values: structuredClone(values) }],
    };
}

function assertWorkflowMigration(name, input, expected) {
    const graphData = graphWith(input);
    assert.equal(repairLegacyWorkflowData(graphData), 1, name);
    assert.deepEqual(graphData.nodes[0].widgets_values, expected, name);
    assert.equal(repairLegacyWorkflowData(graphData), 0, `${name} is idempotent`);
}

for (const testCase of [
    {
        name: "v0.1.0 without creative brief",
        input: [...HEAD, 0.60, 24],
        expected: [...HEAD, 0.60, 24, 3.0],
    },
    {
        name: "v0.1.0 with creative brief",
        input: [...HEAD, 0.60, 24, "保留这段创作要求"],
        expected: [...HEAD, 0.60, 24, 3.0, "保留这段创作要求"],
    },
    {
        name: "v0.1.0 with numeric-looking brief",
        input: [...HEAD, 0.60, 24, "3"],
        expected: [...HEAD, 0.60, 24, 3.0, "3"],
    },
    {
        name: "v0.1.0 with empty brief",
        input: [...HEAD, 0.60, 24, ""],
        expected: [...HEAD, 0.60, 24, 3.0, ""],
    },
    {
        name: "shifted v0.1.1 values",
        input: [...HEAD, 3.0, 0.60, 24, "保留 v0.1.1 创作要求"],
        expected: [...HEAD, 0.60, 24, 3.0, "保留 v0.1.1 创作要求"],
    },
    {
        name: "reported zero/null pollution",
        input: [...HEAD, 0.60, 0, null],
        expected: [...HEAD, 0.60, 24, 3.0],
    },
]) {
    assertWorkflowMigration(testCase.name, testCase.input, testCase.expected);
}

{
    const current = graphWith([...HEAD, 0.60, 24, 3.0, "current brief"]);
    const unrelated = graphWith([...HEAD, 0.60, 24, "leave unchanged"], "OtherNode");
    for (const graphData of [current, unrelated]) {
        const before = structuredClone(graphData);
        assert.equal(repairLegacyWorkflowData(graphData), 0);
        assert.deepEqual(graphData, before);
    }
}

{
    const graphData = {
        definitions: {
            subgraphs: [{
                nodes: [{
                    type: NODE_TYPE,
                    widgets_values: [
                        "official_h3_api", 0.5, 4.0, 6.0,
                        3.0, 0.60, 64, "subgraph brief",
                    ],
                }],
            }],
        },
        nodes: [],
    };
    assert.equal(repairLegacyWorkflowData(graphData), 1);
    assert.deepEqual(
        graphData.definitions.subgraphs[0].nodes[0].widgets_values.slice(4),
        [0.60, 48, 3.0, "subgraph brief"],
    );
}

function widgetNode(drum, maxEvents, minSection, creativeBrief = "") {
    return {
        widgets: [
            { name: "drum_sensitivity", value: drum },
            { name: "max_rhythm_events_for_llm", value: maxEvents },
            { name: "min_section_sec", value: minSection },
            { name: "creative_brief", value: creativeBrief },
        ],
    };
}

function widgetValues(node) {
    return Object.fromEntries(
        node.widgets.map((widget) => [widget.name, widget.value]),
    );
}

for (const testCase of [
    {
        name: "current widget values",
        input: [0.60, 24, 3.0, ""],
        changed: false,
        expected: [0.60, 24, 3.0, ""],
    },
    {
        name: "configured shifted values",
        input: [2.5, 0.70, 16, ""],
        changed: true,
        expected: [0.70, 16, 2.5, ""],
    },
    {
        name: "configured zero/null values",
        input: [0.60, 0, null, ""],
        changed: true,
        expected: [0.60, 24, 3.0, ""],
    },
    {
        name: "configured text brief",
        input: [0.60, 24, "镜头节奏要克制", ""],
        changed: true,
        expected: [0.60, 24, 3.0, "镜头节奏要克制"],
    },
    {
        name: "configured numeric-looking brief",
        input: [0.60, 24, "3", ""],
        changed: true,
        expected: [0.60, 24, 3.0, "3"],
    },
    {
        name: "historical max is clamped",
        input: [0.60, 64, 3.0, ""],
        changed: true,
        expected: [0.60, 48, 3.0, ""],
    },
]) {
    const node = widgetNode(...testCase.input);
    assert.equal(repairLegacyWidgetValues(node), testCase.changed, testCase.name);
    assert.deepEqual(
        Object.values(widgetValues(node)),
        testCase.expected,
        testCase.name,
    );
}

{
    const unknown = [...HEAD, 1.2, 24, 3.0];
    assert.equal(repairSerializedWidgetValues(unknown), false);
    assert.deepEqual(unknown.slice(4), [1.2, 24, 3.0]);
    assert.equal(repairLegacyWidgetValues({ widgets: [] }), false);
}

console.log("widget compatibility checks passed");
