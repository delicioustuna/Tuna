<xsl:stylesheet version="1.0" xmlns:xsl="http://www.w3.org/1999/XSL/Transform">
  <xsl:key name="type" match="member[starts-with(@name, 'T:')][param]" use="substring(@name, 3)" />
  <xsl:key name="property" match="member[starts-with(@name, 'T:')]/param"
           use="concat('P:', substring(../@name, 3), '.', @name)" />

  <xsl:template match="@*|node()">
    <xsl:copy>
      <xsl:apply-templates select="@*|node()" />
    </xsl:copy>
  </xsl:template>

  <xsl:template match="member[starts-with(@name, 'M:')][contains(@name, '.#ctor(')]/summary">
    <xsl:variable name="id" select="substring-before(substring(../@name, 3), '.#ctor(')" />
    <xsl:choose>
      <xsl:when test=". = key('type', $id)/summary">
        <summary>Initializes a new instance of <see cref="T:{$id}" />.<para><see cref="T:{$id}" /> の新しいインスタンスを初期化します。</para></summary>
      </xsl:when>
      <xsl:otherwise><xsl:copy-of select="." /></xsl:otherwise>
    </xsl:choose>
  </xsl:template>

  <xsl:template match="member[starts-with(@name, 'P:')]/summary[count(text()[contains(., ' / ')]) = 1]">
    <xsl:variable name="split" select="text()[contains(., ' / ')]" />
    <xsl:choose>
      <xsl:when test=". = key('property', ../@name)">
        <summary>
          <xsl:copy-of select="$split/preceding-sibling::node()" />
          <xsl:value-of select="substring-before($split, ' / ')" />
          <para>
            <xsl:value-of select="substring-after($split, ' / ')" />
            <xsl:copy-of select="$split/following-sibling::node()" />
          </para>
        </summary>
      </xsl:when>
      <xsl:otherwise><xsl:copy-of select="." /></xsl:otherwise>
    </xsl:choose>
  </xsl:template>
</xsl:stylesheet>
