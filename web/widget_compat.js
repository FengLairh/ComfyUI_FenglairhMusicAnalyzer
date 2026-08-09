const LIMITS = Object.freeze({
    drum_sensitivity: { min: 0.05, max: 0.99, defaultValue: 0.60 },
    max_rhythm_events_for_llm: { min: 8, max: 48, defaultValue: 24 },
    min_section_sec: { min: 1.5, max: 8.0, defaultValue: 3.0 },
});

function finiteNumber(value) {
    if (value === null || value === undefined || value === "") {
        return null;
    }
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
}

function inRange(value, limits) {
    return value !== null && value >= limits.min && value <= limits.max;
}

function findWidget(node, name) {
    return node.widgets?.find((widget) => widget.name === name) ?? null;
}

function setWidgetValue(widget, value) {
    if (widget.value === value) {
        return false;
    }
    widget.value = value;
    return true;
}

function hasLegacyV010Core(values) {
    if (!Array.isArray(values) || values.length < 6) {
        return false;
    }

    const energy = finiteNumber(values[1]);
    const emotion = finiteNumber(values[2]);
    const sectionTarget = finiteNumber(values[3]);
    const drum = finiteNumber(values[4]);
    const maxEvents = finiteNumber(values[5]);

    return (
        ["local_h3_audio_drive", "official_h3_api"].includes(values[0]) &&
        energy !== null && energy >= 0.1 && energy <= 2.0 &&
        emotion !== null && emotion >= 2.0 && emotion <= 10.0 &&
        sectionTarget !== null && sectionTarget >= 3.0 && sectionTarget <= 15.0 &&
        inRange(drum, LIMITS.drum_sensitivity) &&
        maxEvents !== null && Number.isInteger(maxEvents) &&
        maxEvents >= LIMITS.max_rhythm_events_for_llm.min &&
        maxEvents <= 64
    );
}

export function repairSerializedWidgetValues(values) {
    if (!Array.isArray(values)) {
        return false;
    }

    let changed = false;

    // v0.1.0 had six parameter widgets.  creative_brief, when serialized,
    // was the seventh value.  Insert min_section_sec before that brief.
    if (values.length === 6 && hasLegacyV010Core(values)) {
        values.push(LIMITS.min_section_sec.defaultValue);
        changed = true;
    } else if (
        values.length === 7 &&
        hasLegacyV010Core(values) &&
        typeof values[6] === "string"
    ) {
        values.splice(6, 0, LIMITS.min_section_sec.defaultValue);
        changed = true;
    }

    if (values.length < 7) {
        return changed;
    }

    const drum = finiteNumber(values[4]);
    const maxEvents = finiteNumber(values[5]);
    const minSection = finiteNumber(values[6]);

    const valuesAreShifted =
        inRange(drum, LIMITS.min_section_sec) &&
        inRange(maxEvents, LIMITS.drum_sensitivity) &&
        minSection !== null &&
        Number.isInteger(minSection) &&
        minSection >= LIMITS.max_rhythm_events_for_llm.min &&
        minSection <= 64;

    if (valuesAreShifted) {
        [values[4], values[5], values[6]] = [
            maxEvents,
            Math.min(minSection, LIMITS.max_rhythm_events_for_llm.max),
            drum,
        ];
        return true;
    }

    // Remaining repairs apply only to the known current/polluted layout.
    // Unknown layouts are left untouched instead of silently rewriting data.
    if (!inRange(drum, LIMITS.drum_sensitivity)) {
        return changed;
    }

    if (
        !inRange(maxEvents, LIMITS.max_rhythm_events_for_llm) ||
        !Number.isInteger(maxEvents)
    ) {
        values[5] =
            maxEvents !== null && maxEvents > LIMITS.max_rhythm_events_for_llm.max
                ? LIMITS.max_rhythm_events_for_llm.max
                : LIMITS.max_rhythm_events_for_llm.defaultValue;
        changed = true;
    }

    if (!inRange(minSection, LIMITS.min_section_sec)) {
        values[6] = LIMITS.min_section_sec.defaultValue;
        changed = true;
    }

    return changed;
}

function workflowGraphs(graphData) {
    const graphs = [graphData];
    const subgraphs = graphData?.definitions?.subgraphs;
    if (Array.isArray(subgraphs)) {
        graphs.push(...subgraphs);
    }
    return graphs;
}

/**
 * Migrate serialized values before LiteGraph assigns them by position.
 *
 * This must happen before LiteGraph configures nodes.  Otherwise a non-empty
 * creative brief is assigned to min_section_sec and cannot always be
 * recovered by name after the positional array has been consumed.
 */
export function repairLegacyWorkflowData(graphData) {
    let repaired = 0;
    for (const graph of workflowGraphs(graphData)) {
        if (!Array.isArray(graph?.nodes)) {
            continue;
        }
        for (const node of graph.nodes) {
            if (
                node?.type === "FenglairhMusicAnalysisForLLM" &&
                repairSerializedWidgetValues(node.widgets_values)
            ) {
                repaired += 1;
            }
        }
    }
    return repaired;
}

/**
 * Repair values serialized by the incompatible v0.1.1 widget order.
 *
 * ComfyUI stores widget values as an array.  The old order was
 * min_section_sec, drum_sensitivity, max_rhythm_events_for_llm, while the
 * compatibility schema uses drum_sensitivity, max_rhythm_events_for_llm,
 * min_section_sec.  A workflow saved in between therefore needs a one-time
 * value migration after LiteGraph has configured the node.
 */
export function repairLegacyWidgetValues(node) {
    const drumWidget = findWidget(node, "drum_sensitivity");
    const maxEventsWidget = findWidget(node, "max_rhythm_events_for_llm");
    const minSectionWidget = findWidget(node, "min_section_sec");
    if (!drumWidget || !maxEventsWidget || !minSectionWidget) {
        return false;
    }

    const drum = finiteNumber(drumWidget.value);
    const maxEvents = finiteNumber(maxEventsWidget.value);
    const minSectionRaw = minSectionWidget.value;
    const minSection = finiteNumber(minSectionRaw);

    // Values from the incompatible v0.1.1 schema have a distinctive range
    // pattern after loading with the current order: section, drum, max-events.
    const valuesAreShifted =
        inRange(drum, LIMITS.min_section_sec) &&
        inRange(maxEvents, LIMITS.drum_sensitivity) &&
        minSection !== null &&
        Number.isInteger(minSection) &&
        minSection >= LIMITS.max_rhythm_events_for_llm.min &&
        minSection <= 64;

    if (valuesAreShifted) {
        let changed = false;
        changed = setWidgetValue(minSectionWidget, drum) || changed;
        changed = setWidgetValue(drumWidget, maxEvents) || changed;
        changed = setWidgetValue(
            maxEventsWidget,
            Math.min(minSection, LIMITS.max_rhythm_events_for_llm.max),
        ) || changed;
        return changed;
    }

    let changed = false;

    // Fallback for nodes configured outside the normal full-workflow loader.
    // The beforeConfigureGraph migration handles numeric-looking briefs too.
    const creativeBriefWidget = findWidget(node, "creative_brief");
    if (
        typeof minSectionRaw === "string" &&
        minSectionRaw !== "" &&
        creativeBriefWidget &&
        (creativeBriefWidget.value === "" || creativeBriefWidget.value == null)
    ) {
        changed = setWidgetValue(creativeBriefWidget, minSectionRaw) || changed;
        changed = setWidgetValue(
            minSectionWidget,
            LIMITS.min_section_sec.defaultValue,
        ) || changed;
    }

    // The remaining pattern is current layout (possibly with the reported
    // 0/null pollution).  Do not rewrite unknown layouts broadly.
    if (!inRange(drum, LIMITS.drum_sensitivity)) {
        return changed;
    }

    if (
        !inRange(maxEvents, LIMITS.max_rhythm_events_for_llm) ||
        !Number.isInteger(maxEvents)
    ) {
        const repairedMaxEvents =
            maxEvents !== null && maxEvents > LIMITS.max_rhythm_events_for_llm.max
                ? LIMITS.max_rhythm_events_for_llm.max
                : LIMITS.max_rhythm_events_for_llm.defaultValue;
        changed = setWidgetValue(maxEventsWidget, repairedMaxEvents) || changed;
    }

    if (!inRange(minSection, LIMITS.min_section_sec)) {
        changed = setWidgetValue(
            minSectionWidget,
            LIMITS.min_section_sec.defaultValue,
        ) || changed;
    }

    return changed;
}
