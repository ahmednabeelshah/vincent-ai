// OpenCode v2 Promise plugin. It accepts only the pinned provider/model identities.
export default {
  id: 'vincent-free-research',
  async setup(ctx) {
    const allowed = new Set(ctx.options.models);
    const requireFree = ({model}) => {
      if (!allowed.has(model.providerID + '/' + (model.modelID ?? model.id))) {
        throw Error('Vincent requires an allowlisted zero-price OpenCode model');
      }
    };
    await ctx.model.transform(editor => {
      for (const model of editor.list()) {
        const free = model.cost.length > 0 && model.cost.every(tier =>
          [tier.input, tier.output, tier.cache?.read, tier.cache?.write].every(price => price === 0)
        );
        if (!free || !allowed.has(model.providerID + '/' + model.id)) editor.remove(model.providerID, model.id);
      }
    });
    await ctx.session.hook('experimental.model.resolve', requireFree);
    if (ctx.options.automated) {
      await ctx.session.hook('context', event => {
        for (const id of Object.keys(event.tools)) delete event.tools[id];
      });
      await ctx.session.hook('retry', event => {
        event.decision = {retry: false};
      });
    }
  },
};
