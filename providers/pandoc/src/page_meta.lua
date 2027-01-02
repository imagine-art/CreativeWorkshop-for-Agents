-- A web page says how browsers should show it and which program wrote it. Neither is part of the document,
-- and both would end up in the header of the Markdown file.
function Meta(meta)
  for key in pairs(meta) do
    local name = key:lower()
    if name == "viewport" or name == "generator" then
      meta[key] = nil
    end
  end
  return meta
end
