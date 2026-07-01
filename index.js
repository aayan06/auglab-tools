import 'dotenv/config';
import * as z from 'zod';
import { tool } from '@langchain/core/tools';
import { ChatOpenRouter } from '@langchain/openrouter';
import { HumanMessage } from '@langchain/core/messages';

// --- Tool 1: Fetch a random fun fact from an API ---
const getRandomFact = tool(
    async ({}, config) => {
        if (config?.writer) config.writer(`🎲 Fetching a random inspiration fact...\n`);

        const res = await fetch('https://uselessfacts.jsph.pl/api/v2/facts/random');
        const data = await res.json();

        if (config?.writer) config.writer(`✅ Got a fact!\n`);

        return `Random fact: ${data.text}`;
    },
    {
        name: 'get_random_fact',
        description: 'Fetches a random fun fact to use as creative inspiration for a game concept.',
        schema: z.object({}),
    }
);

// --- Tool 2: Get design constraints for a target audience ---
const getAudienceConstraints = tool(
    async ({ audience }, config) => {
        if (config?.writer) config.writer(`🎯 Looking up design constraints for audience: ${audience}...\n`);

        const constraints = {
            kids: 'Simple one-touch controls, bright colors, no reading required, short 2-3 minute sessions, friendly characters, no failure states — just encouragement.',
            adults: 'Complex systems, strategic depth, longer sessions 30+ minutes, mature themes allowed, rewards mastery and experimentation.',
            educational: 'Clear learning objectives, immediate feedback on correct/incorrect answers, progress tracking, age-appropriate vocabulary, concepts reinforced through repetition.',
            elderly: 'Large text and buttons, slow pace, familiar real-world themes like gardens or cards, no time pressure, simple clear instructions.',
            teens: 'Social/multiplayer elements, competitive scoring, customization options, short to medium sessions, pop culture references.',
        };

        const result = constraints[audience.toLowerCase()] || 
            `No specific constraints found for "${audience}". Use general good game design principles.`;

        if (config?.writer) config.writer(`✅ Constraints loaded.\n`);

        return result;
    },
    {
        name: 'get_audience_constraints',
        description: 'Returns game design constraints and guidelines for a specific target audience.',
        schema: z.object({
            audience: z.string().describe('The target audience: kids, adults, educational, elderly, or teens'),
        }),
    }
);

// --- Set up model with both tools ---
const tools = [getRandomFact, getAudienceConstraints];
const toolMap = Object.fromEntries(tools.map(t => [t.name, t]));

const model = new ChatOpenRouter({
    model: 'nvidia/nemotron-3-ultra-550b-a55b:free',
    apiKey: process.env.OPENROUTER_API_KEY,
});

const modelWithTools = model.bindTools(tools);

// --- Change this to whatever audience you want ---
const targetAudience = 'kids';

const messages = [new HumanMessage(
    `You are a creative game designer. Use the get_random_fact tool to fetch a random inspiration fact, 
     and use the get_audience_constraints tool to get design guidelines for "${targetAudience}". 
     Then generate a unique, detailed game concept that is inspired by the fact and follows the audience constraints.
     Include: game title, core mechanic, win condition, and why it suits the audience.`
)];

let response = await modelWithTools.invoke(messages);

// --- Loop until no more tool calls ---
while (response.tool_calls && response.tool_calls.length > 0) {
    messages.push(response);
    console.log('Tool calls:', response.tool_calls.map(t => t.name));

    for (const toolCall of response.tool_calls) {
        const selectedTool = toolMap[toolCall.name];
        if (!selectedTool) throw new Error(`Unknown tool: ${toolCall.name}`);
        const toolMessage = await selectedTool.invoke(toolCall);
        messages.push(toolMessage);
    }

    response = await modelWithTools.invoke(messages);
}

// --- Stream the final response ---
const stream = await modelWithTools.streamEvents(messages, { version: 'v2' });

process.stdout.write('\n🎮 Game Concept:\n\n');
for await (const event of stream) {
    if (event.event === 'on_chat_model_stream') {
        const chunk = event.data?.chunk?.content;
        if (chunk) process.stdout.write(chunk);
    }
}
console.log('\n');